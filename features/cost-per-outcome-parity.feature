Feature: Cost per outcome is the same figure in verdryx and in tokenfuse

  @decided 2026-12-29: verdryx gives cost per outcome in machine form, in
  whole microdollars, and shows on tokenfuse's published data set that it
  reaches tokenfuse's own figures.

  # @test:test_the_copies_are_the_bytes_source_names
  Scenario: The data set is tokenfuse's, byte for byte
    Given the copies under tests/parity and the SOURCE file beside them
    When each copy is hashed
    Then it matches the sha256 SOURCE names at the tokenfuse commit SOURCE names

  # @test:test_the_shared_trace_reduces_to_tokenfuses_figures
  # @test:test_cost_per_correct_json_prints_the_rows
  # @test:test_cost_per_correct_json_reads_a_trace_directory
  Scenario: The shared trace reduces to the published figures
    Given the shared calls.parquet
    When cost-per-correct reads it with --json
    Then runs, microdollars, calls and blocked calls per label are tokenfuse's
    And the runs without a label are a row of their own with a null outcome

  # @test:test_a_blocked_rows_label_counts_and_its_cost_does_not
  # @test:test_a_policy_refusal_is_not_one_of_the_blocked_calls
  Scenario: A blocked call names the outcome and costs nothing
    Given a run whose last call was blocked and carries a label
    Then the run counts under that label
    And the estimate on the blocked row is not spend

  # @test:test_a_guardrail_row_is_spend_and_not_a_call
  # @test:test_every_cost_only_decision_is_spend_and_not_a_call
  # @test:test_a_guardrail_row_is_not_a_served_call
  Scenario: A guardrail charge is spend and not a call
    Given a call with a guardrail row beside it
    Then both costs are spend
    And one call is counted, in the outcome rows and in the model report

  # @test:test_the_label_is_that_of_the_highest_step
  # @test:test_a_label_spelled_untagged_in_a_trace_is_its_own_row
  Scenario: The highest step names the outcome
    Given a run whose rows are out of step order in the file and in time
    Then its label is the one on its highest labelled step

  # @test:test_a_total_from_a_trace_never_passes_through_a_float
  # @test:test_a_total_from_records_is_rounded_once_not_per_record
  # @test:test_records_carry_no_call_counts_and_no_label_is_null
  # @test:test_a_cost_that_is_no_amount_is_refused
  Scenario: A total is exact, and rounded once if at all
    Given costs from a trace or from an export of runs
    Then a trace's microdollars are added as integers
    And an export's amounts are rounded once per label, and no amount is refused
