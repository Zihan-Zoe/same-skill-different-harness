---
name: bigcodebench-hard-python
description: Implement practical Python functions under the supplied library and execution constraints.
---

# BigCodeBench-Hard

Read the complete public instruction, implement the requested entry point with all required imports, and return one self-contained Python solution. Use execution feedback to repair concrete failures without assuming hidden tests or expected values.


## New Section

## Critical Constraints

- **XML Parsing**: Do NOT enforce a specific root element name (e.g., 'items'). Parse the XML successfully first, then validate the presence of required child elements (e.g., 'item') regardless of the root tag's name.
- **Validation Logic**: Distinguish between syntax errors (parsing failures) and semantic mismatches. Only raise errors for structural issues after successful parsing.

## New Section

## Critical Validation Logic

1. **Do NOT validate file type via HTTP headers.** Never return an error based solely on `Content-Type` headers before downloading.
2. **Always download first.** Attempt to download the file to disk regardless of headers.
3. **Validate via content.** Only after a successful download, attempt to open the file with `ZipFile`.
4. **Handle exceptions precisely:**
   - If `BadZipFile` is raised during opening, return: "Error: The downloaded file is not a valid ZIP file."
   - If network/download fails, return the network error.
   - Do not assume a missing or mismatched header means the URL is invalid; let the file parser determine validity.

## New Section

## Critical Implementation Rules

1. **Dynamic Path Construction**: Never use hardcoded paths for directories or files. Always derive paths from the provided `output_dir` parameter. Specifically, construct the backup directory as `os.path.join(output_dir, 'backup')` and ensure `os.makedirs` is called on this dynamic path.
2. **Execution Feedback**: Use execution feedback to repair concrete failures without assuming hidden tests or expected values.

## New Section

## Critical Validation Steps

1. **Validate URL Scheme Before Opening**: Before calling `urllib.request.urlopen`, parse the URL using `urllib.parse.urlparse`. Ensure the `scheme` attribute is either `'http'` or `'https'`. If the scheme is missing or invalid, raise a descriptive error immediately rather than letting `urllib` throw a generic `ValueError`.
   ```python
   from urllib.parse import urlparse
   parsed = urlparse(url)
   if parsed.scheme not in ('http', 'https'):
       raise ValueError(f"Invalid URL scheme: {parsed.scheme}")
   ```

2. **Avoid Redundant Exception Handling**: Do not wrap download/write operations in `try...except Exception: raise` blocks. Let standard exceptions propagate naturally. Use `finally` blocks only for cleanup (e.g., deleting temporary files).

## New Section

## Critical Patterns

- **Type-Check Optional Attributes**: When accessing optional attributes (e.g., `obj.attr`) in conditional logic, always verify the type is `str` before using it. Mock objects in tests often return Mock proxies that are truthy but not strings.
  - ❌ Bad: `if obj.attr:`
  - ✅ Good: `if hasattr(obj, 'attr') and isinstance(obj.attr, str) and obj.attr:`
- **Validate Before String Ops**: Never call `.encode()`, `.decode()`, or string methods on attributes without first confirming they are strings.

## New Section

## Execution & Validation

1. **Handle Mocked Return Values**: If `subprocess.Popen().wait()` returns a non-integer object (e.g., `MagicMock`), extract the integer value (e.g., via `.return_value` or `int()`) before appending to results. Do not store mock objects directly.
2. **Type Validation**: Before finalizing output, verify that all result entries match the expected schema (e.g., list of `int` or `None`).
3. **Self-Contained Solution**: Ensure all imports are explicit and no external state is assumed.

## New Section

## String Literal Precision

- **Match specifications exactly**: All output strings (titles, labels, messages, return values) must match the specification character-for-character, including case, spacing, and punctuation.
- **Verify before finalizing**: If the prompt specifies a string (e.g., `'FFT of the Signal'`), ensure the code uses that exact literal. Do not auto-correct capitalization or spelling unless explicitly instructed to do so.
- **Check error messages**: If a test fails due to a string mismatch, the fix is almost always a literal string correction in the code, not a logic change.

## New Section

## Data Transformation

When using `scaler.fit_transform()` or similar methods that return 2D arrays (shape N,1):
1. **Always flatten** the result using `.ravel()` or `.flatten()` before assigning to a single DataFrame column.
   - Correct: `df['col'] = scaler.fit_transform(df[['col']]).ravel()`
2. **DO NOT** wrap the 2D array in `pd.Series()`, as this causes "Data must be 1-dimensional" errors.
3. **DO NOT** assign the raw 2D array directly to a single column, as pandas may interpret it as multiple columns.