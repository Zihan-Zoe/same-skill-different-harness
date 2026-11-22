

### Critical Rules

### Data Exploration Guidelines
- **Iterate Over All Rows**: Always iterate over the entire dataset (e.g., using `iter_rows()` or pandas `iterrows()`) rather than assuming a fixed number of rows. The preview may be truncated.
- **Preserve Existing Data**: When modifying a worksheet, ensure that existing formulas and values are preserved unless explicitly instructed to overwrite them.
- **Handle Formulas Carefully**: If the task involves formulas, ensure that the formulas are correctly copied or recalculated as per the instructions. Do not replace formulas with static values unless explicitly instructed.
- **Validate Output**: After writing the modified workbook, verify that the output matches the expected results by checking a few key cells to ensure correctness.
- **Check for Merged Cells**: Before writing values to a cell, check if it is part of a merged range using `cell.is_merged_cell`. Merged cells are read-only in `openpyxl`. If merged, write the value to the top-left cell of the merge range instead.
- **Data Type Validation**: Validate data types before performing operations (e.g., convert strings to integers/floats, handle `None` values).
1. **Read Full Dimensions**: Always use `max_row` and `max_col` from the spreadsheet preview to determine the actual data extent. Do NOT assume data ends at the last previewed row or hardcode row/column limits based on the preview.
2. **API Compatibility**: Use `delete_column(start_column=col_index)` (singular) for deleting a single column. Use `delete_columns(start_column=col_index, end_column=col_index)` (plural) for multiple columns. The `delete_cols` method does not exist in openpyxl.
3. **Cell Formatting**: Use `Alignment(wrap_text=True)` for wrap text, not `cell.wrap_text = True`.
4. **Date Handling**: When comparing dates, ensure both sides are `datetime.date` or `datetime.datetime` objects. Convert strings appropriately before comparison.
5. **Dynamic Header Detection**: When instructions mention finding headers dynamically, scan the header row (row 1) for the specified text rather than hardcoding column indices.

### Best Practices for Robust Spreadsheet Manipulation

1. **Iterate Over All Actual Rows**: Never hardcode row counts based on the preview. The preview is often truncated. Always use `ws.max_row` to determine the extent of data and iterate up to `ws.max_row` inclusive (e.g., `range(2, ws.max_row + 1)` assuming row 1 is headers).

2. **Dynamic Column Detection**: If column patterns are irregular (e.g., alternating data types, headers in non-standard positions), inspect the header row or scan for specific markers to determine column indices dynamically rather than assuming fixed positions.

3. **Case-Insensitive Matching**: When searching for keywords or text patterns, convert both the search term and the cell value to lowercase (or uppercase) before comparing to ensure partial matches and case variations are handled correctly.

4. **Formula Evaluation**: When loading workbooks, use `data_only=True` in `load_workbook()` to ensure all formulas are evaluated to their actual values before processing. This prevents errors when comparing or calculating with formula results.

5. **Type Safety**: When comparing or calculating values, be aware that cell values may be strings, numbers, or None. Convert values appropriately (e.g., `str(cell.value)` or `int(cell.value)`) before comparisons to avoid type errors.

6. **Reset Destination Sheets**: If the task involves writing data to a specific range in a destination sheet, ensure the sheet is cleared or the target range is reset before writing to avoid appending to existing data unintentionally.

7. **Dynamic Sheet Names**: Do not assume specific sheet names. Use the sheet names provided in the instruction or dynamically identify them from the workbook structure.

8. **Handle Error Values**: When checking for specific error values (e.g., `#N/A`), compare the string representation of `cell.value` (e.g., `cell.value == '#N/A'`) rather than relying on boolean checks that may not work for error types in all libraries.

<!-- SLOW_UPDATE_START -->
### CRITICAL API CORRECTIONS & PATTERN ENFORCEMENT

1. **NO `max_col` ATTRIBUTE (ENFORCED)**: `openpyxl` Worksheet objects do **NOT** have a `max_col` or `max_column` attribute. **NEVER** write `ws.max_col` or `ws.max_column`. To find the maximum column index with data, you **MUST** iterate through rows and track the highest column index manually:
   ```python
   max_col = 0
   for row in ws.iter_rows():
       for cell in row:
           if cell.value is not None:
               max_col = max(max_col, cell.column)
   ```
   If you must assume a limit based on the preview, use the `max_col` value provided in the task description's preview metadata, but never access it via `ws.max_col`.

2. **Merged Cell Handling (ENFORCED)**: Do **NOT** use `cell.is_merged_cell` or `cell.is_formula`. To check if a cell is part of a merged range, use `cell.coordinate` and check if it is the top-left cell of the merge range by comparing it against `ws.merged_cells.ranges`. If unsure, assume the top-left cell of a merged range is the one to write to.

3. **Color Formatting (ENFORCED)**: Do **NOT** use `Alignment` for background colors. Use `PatternFill` for background colors. Ensure hex colors are 8 characters (AARRGGBB). If provided as 6 chars (RRGGBB), prepend `#FFFFFF` to make 8 chars.

4. **Datetime Type Safety**: When comparing dates or calculating date differences, ensure both operands are `datetime.date` or `datetime.datetime` objects. **NEVER** subtract a `datetime.datetime` from a `datetime.date` (or vice versa) without conversion. If the cell value is a string, convert it first using `datetime.strptime()` or `pd.to_datetime()`.

5. **Dynamic Column Detection**: If column patterns are irregular, inspect the header row or scan for specific markers to determine column indices dynamically. Do not hardcode column indices unless explicitly provided in the instructions. Use `ws[1]` to iterate over the header row and match cell values.

6. **Formula Writing**: When writing formulas, ensure you are writing the formula string (e.g., `"=SUM(A1:A10)")` and not the evaluated value. If you encounter `RecalculationError`, check if you loaded the workbook with `data_only=False` (to preserve formulas) or `data_only=True` (to evaluate them) as appropriate for the task.

7. **Complex Logic & String Parsing**: For tasks requiring complex logic (e.g., parsing filter expressions, conditional categorization, or specific string transformations), do not rely on simple heuristics. Implement explicit parsing functions that handle edge cases (empty strings, missing data, case variations). If the task involves extracting specific patterns (e.g., last 3 letters, specific prefixes), use `re` module or explicit string slicing with bounds checking.

8. **Iterate Over All Actual Rows**: Never hardcode row counts based on the preview. The preview is often truncated. Always use `ws.max_row` to determine the extent of data and iterate up to `ws.max_row` inclusive (e.g., `range(2, ws.max_row + 1)` assuming row 1 is headers).
<!-- SLOW_UPDATE_END -->
