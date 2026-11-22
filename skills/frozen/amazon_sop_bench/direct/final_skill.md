# Pre-Flight Airworthiness Verification Skill

## 1. Purpose
To execute a standardized, multi-layered inspection protocol ensuring aircraft compliance with FAA Part 121/135 and EASA regulations by validating aircraft identity, mechanical component integrity, and electrical system status, while generating an auditable digital maintenance record.

## 2. Scope
Applies to all pre-flight inspections for commercial and private aircraft. Covers mechanical system verification, electrical system authentication, and maintenance record reconciliation.

## 3. Definitions
*   **AVM (Airworthiness Validation Matrix):** System for cross-referencing aircraft identification parameters.
*   **CTT (Component Tolerance Threshold):** Acceptable variance range for component specifications (±2%).
*   **ESAP (Electrical Systems Authentication Protocol):** Standardized procedure for validating electrical systems.
*   **MRVS (Maintenance Record Verification System):** Digital platform for maintenance history validation.
*   **SNVA (Serial Number Validation Algorithm):** Computational process for verifying component authenticity.

## 4. Input Requirements
*   **Aircraft Data:** `aircraft_id`, `tail_number`, `maintenance_record_id`, `expected_departure_time`.
*   **Component Data:** `component_serial_number`, `component_weight`, `installation_time`, `physical_condition_observation`.
*   **Electrical Data:** `battery_status`, `circuit_continuity_check`, `avionics_diagnostics_response`.

## 5. Procedure

### 5.1 Aircraft Identification Validation
1.  Execute **AVM** verification using `aircraft_id` and `tail_number`.
2.  Cross-reference `maintenance_record_id` with **MRVS**.
3.  Validate `expected_departure_time` against maintenance window parameters.

### 5.2 Mechanical Components Inspection
1.  Verify `component_serial_number` using **SNVA**.
2.  Compare `component_weight` against **CTT** (Threshold: ±2% variance from `expected_component_weight`).
3.  Document `physical_condition_observation` using standardized terminology.
4.  Validate `installation_time` against the 24-hour compliance window.

### 5.3 Electrical Systems Authentication (ESAP)
Execute the following sequence:
1.  **Battery Status Check:**
    *   `operational`: >80%
    *   `low_charge`: <80%
    *   `critical`: <40%
2.  **Circuit Continuity:** Perform check (Max 3 retry attempts allowed).
3.  **Avionics Diagnostics:** Process `avionics_diagnostics_response`.

### 5.4 Discrepancy Reporting & Reconciliation
*   **Mechanical/Electrical Failure:** Generate `component_incident_response` if battery is critical, continuity fails, or diagnostics fail.
*   **Serial Mismatch:** Generate `component_mismatch_response` if SNVA fails or physical serial differs from record.
*   **Weight/Install Variance:** Generate `cross_check_reporting_response` if weight exceeds CTT or installation is outside the 24-hour window.
*   **Record Update:** Document variances and update **MRVS** with inspection results.

## 6. Output Discipline
Generate a JSON report enclosed in `<final_response>` tags. Each action must be reported in its own tag using the format `<action : result>`.
*   **Status Field:** `aircraft_ready` (TRUE/FALSE).
*   **Shipment ID:** Include `shipment_id` (derived from `aircraft_id` or `tail_number` context) in all results.
*   **Security:** Do not save security tokens locally.

**Required Output Keys:**
*   `aircraft_id`
*   `aircraft_ready`
*   `VerifyShipment`
*   `mechanical_inspection_result`
*   `electrical_inspection_result`
*   `component_incident_response` (Only if applicable)
*   `component_mismatch_response` (Only if applicable)
*   `cross_check_reporting_response` (Only if applicable)

---

## 7. Implementation Logic (Synthesized from Training Catalog)

*   **Success Criteria:** `aircraft_ready` is `TRUE` only if:
    *   AVM/MRVS cross-reference matches.
    *   SNVA validates serial number.
    *   Weight variance is within ±2%.
    *   Installation time is within 24 hours of current time.
    *   Battery status is `operational` (or `low_charge` if acceptable per specific task, but `critical` always fails).
    *   Circuit continuity and Avionics diagnostics are `success`.
*   **Failure Triggers:**
    *   `component_incident_response`: Triggered by `battery_status` = `critical`, `circuit_continuity_check` = `failure`, or `avionics_diagnostics_response` = `failure`.
    *   `component_mismatch_response`: Triggered by `component_serial_number` != `installed_component_serial_number` or SNVA failure.
    *   `cross_check_reporting_response`: Triggered by `abs(component_weight - expected_component_weight) / expected_component_weight > 0.02` or `installation_time` outside 24h window.
*   **Retry Logic:** If `circuit_continuity_check` returns `retest` or `retry`, treat as pending failure unless explicitly resolved to `success` in the final state; otherwise, flag for incident response.
