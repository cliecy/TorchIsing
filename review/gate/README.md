# Check the installed package

After a non-editable installation, run `python -I review/gate/gate.py`
from the project root. The default CPU check hides CUDA. Add
`--require-native` to require all seven native modules. Check for a zero
exit status and JSON with `ok` true. Use `--help` for optional device checks.
