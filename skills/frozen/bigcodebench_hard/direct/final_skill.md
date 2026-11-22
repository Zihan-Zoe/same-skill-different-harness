# Domain Skill: Robust Remote Data Ingestion and Transformation Pipeline

## Purpose
To securely fetch, validate, parse, and transform remote data sources (XML, JSON, HTML, CSV) into structured Pandas DataFrames while enforcing strict error handling, encoding management, and resource cleanup.

## Prerequisites
- **Network**: Active internet connection.
- **Libraries**: `requests`, `urllib`, `lxml`, `pandas`, `bs4`, `json`, `csv`, `chardet`.
- **Environment**: Standard Python 3 environment with necessary HTTP and parsing modules installed.

## General Procedure

### 1. Input Validation & Pre-Flight Checks
Before initiating any network request:
- **URL Verification**: Ensure the input URL is a valid string and not empty.
- **Parameter Integrity**: Verify that required parameters (e.g., `table_id`, `column_name`, `output_path`) are provided and non-null.
- **Resource Safety**: If the operation involves downloading files, ensure the target directory exists or create it safely.

### 2. Secure Data Retrieval
- **HTTP Request**: Initiate a GET request with a defined timeout (e.g., 5–10 seconds) to prevent hanging connections.
- **Status Code Handling**: Explicitly check the HTTP response status. Raise `requests.exceptions.HTTPError` immediately for non-2xx responses (e.g., 404, 500).
- **Content Verification**:
  - For **XML**: Verify the response is not empty before parsing.
  - For **JSON**: Check for empty content; return an empty dict or raise `ValueError` if encoding cannot be detected for non-empty content.
  - For **HTML**: Confirm the presence of expected structural elements (e.g., `<table>`, `<tr>`) before processing.

### 3. Parsing and Transformation
- **Encoding Detection**: Use `chardet` or similar tools to detect the character encoding of the raw bytes. If detection fails for non-empty content, raise `ValueError`.
- **Structural Parsing**:
  - **XML**: Use `lxml` to parse the tree. Validate that the root structure matches expectations. If the structure is invalid or missing required elements, raise `ValueError`.
  - **HTML**: Use `BeautifulSoup` to locate specific IDs or the first available table. If the target ID is missing, raise `ValueError` with a specific message (e.g., "Table with the specified ID not found."). If the table exists but has no rows (`<tr>`), return an empty DataFrame.
  - **JSON**: Parse the raw string. Handle malformed JSON by raising `ValueError`.
  - **CSV**: Read the file content. Verify the existence of the requested column. If missing, delete the temporary file and raise `ValueError`.

### 4. Data Construction
- **DataFrame Creation**: Convert the parsed data into a `pandas.DataFrame`.
  - Ensure column names are derived correctly from XML child elements, HTML `<th>` tags, or CSV headers.
  - If no headers are found in HTML/CSV, assign generic column names (e.g., `['col_0', 'col_1']`).
- **Data Cleaning**: Remove rows with critical missing data if specified, or handle nulls according to the specific domain logic.

### 5. Output and Cleanup
- **Return Value**: Return the constructed DataFrame (or tuple containing DataFrame and plot objects if visualization is required).
- **Resource Management**:
  - **Temporary Files**: If a file was downloaded solely for processing (e.g., CSV counting task), delete the file immediately after reading to prevent disk bloat.
  - **Error Reporting**: If an exception occurs during the process, catch it, format the message (e.g., "Error: [original message]"), and return the error string or raise the specific exception as defined in the domain constraints.

## Common Failure Avoidance Strategies

| Failure Scenario | Prevention Mechanism |
| :--- | :--- |
| **Network Timeout** | Always set a `timeout` parameter in `requests.get()` (e.g., 5s). |
| **Invalid Encoding** | Wrap decoding logic in a try-except block; if `chardet` fails on non-empty data, raise `ValueError`. |
| **Missing Columns/IDs** | Perform a `in` check on DataFrame columns or `find` check on HTML elements before processing. |
| **Corrupt Files** | Validate file signatures (e.g., ZIP headers) or XML well-formedness before attempting deep parsing. |
| **Disk Space Exhaustion** | Delete downloaded temporary files immediately after processing; avoid storing large datasets in memory if streaming is possible. |
| **Empty Data Sets** | Explicitly check for empty lists or DataFrames before plotting or calculating statistics to avoid `ValueError` in downstream steps. |

## Output Discipline
- **Success**: Return the primary data structure (DataFrame) or a tuple of (DataFrame, Plot Object) if visualization is part of the workflow.
- **Failure**:
  - Raise `ValueError` for data integrity issues (missing columns, invalid structure, empty inputs).
  - Raise `requests.exceptions.HTTPError` for network failures.
  - Return a descriptive string starting with "Error: " if the function signature dictates returning a string on failure instead of raising.
- **Logging**: Log the source URL, processing time, and row count for auditability (optional but recommended).
