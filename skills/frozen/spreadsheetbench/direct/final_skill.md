# SpreadsheetBench: Workbook Inspection, Editing, Preservation, and Verification

## Overview
This skill provides a standardized procedure for spreadsheet agents to interact with Excel workbooks using Python and the `openpyxl` library. It covers the full lifecycle of a task: loading the file, inspecting data structures, performing cell-level and sheet-level manipulations, preserving formatting and structural integrity, and verifying the final output.

## Prerequisites
- Python environment with `openpyxl` installed (`pip install openpyxl`).
- Access to the target `.xlsx` file path.
- Understanding of Excel's coordinate system (Column Letters, Row Numbers).

## Core Workflow

### 1. Inspection and Loading
Before making changes, the agent must load the workbook and inspect its structure to ensure the correct file is being modified and to understand the data layout.

- **Load Workbook**: Use `load_workbook()` to open the file.
- **Identify Active Sheet**: Determine which sheet contains the data to be manipulated.
- **Inspect Dimensions**: Check the number of rows and columns to define working ranges dynamically.
- **Verify Data Types**: Confirm if cells contain strings, numbers, dates, or formulas, as this affects how values are read and written.

### 2. Cell-Level Manipulation Strategies
Agents must handle cell operations carefully to avoid breaking existing formulas or formatting.

- **Reading Values**:
  - Use `cell.value` to retrieve data.
  - Handle `None` (empty cells) explicitly to avoid errors in logic.
  - Be aware that `openpyxl` may return a formula string if the cell contains a formula; use `cell.data_type` or `cell.value` context to decide whether to evaluate or preserve.

- **Writing Values**:
  - Assign values directly to `cell.value`.
  - **Preserve Formatting**: If a cell previously had formatting (e.g., bold, color, number format), do not overwrite the cell object entirely. Instead, modify the value and then re-apply the existing style or ensure the write operation does not strip styles.
  - **Date/Time Handling**: Excel stores dates as serial numbers. When writing dates, ensure the value is a `datetime` object or a float representing the serial number, and apply the appropriate number format (e.g., `DD/MM/YYYY`, `HH:MM:SS`) to the cell style.

- **Formulas**:
  - To replace a formula with a calculated value, write the result to the cell.
  - To preserve a formula, do not modify the cell's value unless explicitly instructed to change the logic.

### 3. Sheet-Level Manipulation Strategies
Operations affecting entire rows, columns, or sheets require careful iteration and state management.

- **Row Operations (Insert/Delete)**:
  - **Deletion**: Iterate through rows in reverse order (bottom to top) when deleting to prevent index shifting errors.
  - **Insertion**: Use `sheet.insert_rows()` or `sheet.insert_cols()`. Note that this shifts existing data; ensure the target range is clear or data is moved first.
  - **Dynamic Ranges**: Avoid hardcoding row numbers. Use `max_row` and `max_column` attributes of the worksheet to determine the extent of data.

- **Column Operations**:
  - **Reordering**: Use `sheet.insert_cols()` to shift columns.
  - **Hiding/Unhiding**: Use `sheet.hide()` or `sheet.unhide()` on specific columns.
  - **Formatting**: Apply styles to entire columns using `sheet.column_dimensions['A'].number_format`.

- **Cross-Sheet Operations**:
  - When aggregating data from multiple sheets, iterate through `workbook.sheetnames`.
  - Use `sheet['ColumnLetter']` to access columns by name for robustness against column shifts.

### 4. Formatting and Style Preservation
A critical constraint is maintaining the visual integrity of the workbook unless explicitly told to change it.

- **Number Formats**:
  - Apply formats like `DD/MM/YYYY`, `00:00:00`, or currency symbols using `cell.number_format`.
  - For time extraction (e.g., getting "00:00:00" from a datetime), ensure the cell style is set to a time format, not just a string manipulation.

- **Text Alignment and Fonts**:
  - Set alignment (`cell.alignment`), font (`cell.font`), and fill (`cell.fill`) properties individually.
  - When applying styles to a range, ensure consistency across all cells in that range.

- **Conditional Logic for Display**:
  - If instructions require showing a hyphen instead of zero or changing text color for negatives, implement this logic in the data processing step before writing to the cell, or apply conditional formatting rules if the requirement is dynamic.

### 5. Verification and Saving
After modifications, the agent must verify the changes and save the file safely.

- **Verification Steps**:
  - **Spot Check**: Read back specific cells that were modified to ensure the value matches the expected result.
  - **Structure Check**: Verify that no rows were accidentally deleted or shifted incorrectly (e.g., check row counts).
  - **Formula Integrity**: Ensure that cells intended to remain as formulas still contain formula strings, not calculated values.

- **Saving**:
  - Use `save()` to write changes to disk.
  - **Backup Strategy**: Before saving, it is best practice to save a copy of the original file (e.g., `filename_backup.xlsx`) to prevent data loss if an error occurs during execution.
  - Ensure the file is saved in `.xlsx` format.

## General Best Practices

1.  **Dynamic Range Detection**: Never assume a fixed number of rows or columns. Always query `ws.max_row` and `ws.max_column` to define loops.
2.  **Error Handling**: Wrap file operations and cell accesses in `try-except` blocks to handle missing files, invalid coordinates, or data type mismatches gracefully.
3.  **Case Insensitivity**: When searching for text (e.g., "Invoice No."), perform comparisons in a case-insensitive manner.
4.  **Preservation First**: When in doubt about formatting, inspect the cell's current style before modifying it. If the instruction says "all other formatting should remain unchanged," explicitly copy the style from a source cell or preserve the original style object.
5.  **No Hardcoding**: Avoid hardcoding column letters or row numbers where possible. Use variables to store these values based on the workbook's actual structure.

## Common Pitfalls to Avoid

- **Index Shifting**: Deleting rows from top to bottom causes indices to shift, leading to incorrect deletions. Always iterate backwards.
- **String vs. Number**: Treating Excel numbers as strings can lead to calculation errors. Use `float()` or `int()` conversion only when necessary for logic, but preserve the original type for display if required.
- **Overwriting Formulas**: Writing a value to a cell that contains a formula will replace the formula with the value. Verify if the user wants the result or the formula preserved.
- **Time Formatting**: Simply extracting the time part of a datetime string does not create a formatted time cell. The cell must have a time number format applied to display correctly.
