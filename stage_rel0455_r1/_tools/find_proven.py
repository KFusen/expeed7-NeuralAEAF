import ast
p = "/mnt/c/Users/chyfa/.gemini/antigravity/scratch/z8-311-expeed7-models/selftrain/z8_probe/stage_r19/stage_r19_partC_card_wsl.py"
tree = ast.parse(open(p, encoding="utf-8").read())
for n in ast.walk(tree):
    if isinstance(n, ast.Assign) and any(
            getattr(t, "id", "") == "proven" for t in n.targets):
        print(n.lineno, n.end_lineno, type(n.value).__name__,
              len(n.value.values) if isinstance(n.value, ast.BoolOp) else 1)
