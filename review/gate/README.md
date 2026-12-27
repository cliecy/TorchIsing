# Check the installed package

After a non-editable installation, run `python -I review/gate/gate.py`
from the project root. The default CPU check hides CUDA. Add
`--require-native` to require all eight native modules. Check for a zero
exit status and JSON with `ok` true. The `native` map reports
`_native`, `_breakout`, `_structure`, `_flow`, `_opening`, `_sprint`,
`_dense_bins` and `_flash` without their leading underscores. Without
`--require-native`, a successful CPU check can have missing extensions. Use `--help` for optional device checks.
