"""Auto-load every plugin module in this folder: dropping a new file here is all it takes."""
import importlib, pkgutil
for _m in pkgutil.iter_modules(__path__):
    if _m.name != "base": importlib.import_module(f"{__name__}.{_m.name}")
