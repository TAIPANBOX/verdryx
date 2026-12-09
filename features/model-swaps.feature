Feature: verdryx notices when the model serving an agent changed after its last eval

  @decided 2026-12-09: when the served model in the records changes, verdryx
  can say the graded set is due again and show the difference in accuracy;
  this first step detects the change and reports it, and the rerun itself is
  the operator's command, because a rerun calls a priced model and nothing
  priced runs by default. The subject is the agent or the key: tokenfuse's
  trace has no route column, and none is invented.

  # @test:test_a_model_that_replaced_another_is_a_swap_with_its_first_hour
  Scenario: A model that replaced another is named with the time it took over
    Given a trace where one agent's calls went to one model and then to another
    When verdryx reads which models served the agent
    Then the second model is new from its first call
    And the first model stopped after its last call

  # @test:test_a_refused_call_served_no_model_and_is_counted_apart
  Scenario: A refused call served no model
    Given calls the breaker or the policy plane refused, naming another model
    When verdryx reads which models served the agent
    Then those calls are counted apart and change nothing

  # @test:test_a_call_nobody_can_attribute_is_counted_never_bucketed
  Scenario: A call nobody can attribute is counted, never put under an agent
    Given a served call with no agent id
    When verdryx reads which models served each agent
    Then the call is counted as unattributed and belongs to no agent

  # @test:test_a_model_that_began_serving_after_the_last_eval_makes_the_eval_due
  Scenario: A model that began serving after the last eval makes the eval due
    Given an agent whose last eval ran before a new model began serving it
    When verdryx compares the trace with the eval store
    Then the agent's eval is due, naming the new model and when it began

  # @test:test_an_eval_taken_after_the_swap_is_not_due
  Scenario: An eval taken after the change is not due
    Given an agent evaluated again after the new model began serving it
    When verdryx compares the trace with the eval store
    Then the agent's eval is not due

  # @test:test_the_evaluated_model_that_stopped_serving_makes_the_eval_due
  Scenario: The model the last eval measured no longer serves the agent
    Given an agent whose last eval measured a model that then stopped serving it
    When verdryx compares the trace with the eval store
    Then the agent's eval is due, saying the evaluated model stopped serving it

  # @test:test_an_agent_never_evaluated_is_named_as_such_not_as_due_or_fine
  Scenario: An agent never evaluated is named as such
    Given an agent with no eval run in the store
    When verdryx compares the trace with the eval store
    Then it says there is no eval run of this agent, neither due nor fine

  # @test:test_a_trace_without_a_model_column_is_refused
  Scenario: A trace that does not say which model served is refused
    Given a Parquet file with no model column
    When verdryx reads it
    Then it refuses, rather than reporting no change over data that was never there

  # @test:test_model_swaps_command_reports_the_swap_and_the_eval_due
  Scenario: The report prints the command to run and runs nothing
    Given a trace with a model change and an eval of the agent from before it
    When the operator runs verdryx model-swaps
    Then the report names the change and the eval that is due
    And it prints the verdryx eval command for the new model instead of running it

  # @test:test_a_hostile_model_name_cannot_inject_into_the_printed_command_or_the_terminal
  Scenario: A model name from the trace cannot reach the operator's shell or terminal
    Given an agent whose requests named a model carrying a command separator and a terminal escape
    When the report prints the command to rerun its eval
    Then the name is quoted as one word and its escape is written out, not sent to the terminal

  # @test:test_two_models_mixed_throughout_is_a_mix_not_a_swap
  Scenario: A router mixing two models throughout is no change
    Given an agent whose calls alternate between two models for the whole window
    When verdryx reads which models served the agent
    Then neither model is new and neither stopped

  # @test:test_the_evaluated_model_whose_first_traced_call_follows_the_eval_is_not_new
  Scenario: The evaluated model is never new to its own eval
    Given an eval that ran before the window's first call, of the only model serving
    When verdryx compares the trace with the eval store
    Then the agent's eval is not due

  # @test:test_too_few_calls_to_tell_a_change_from_a_mix_is_unmeasured
  Scenario: Too few calls to tell a change from a mix
    Given an agent with fewer than six served calls across two models
    When verdryx compares the trace with the eval store
    Then it says there are too few calls to tell, and the eval is not due

  # @test:test_a_call_with_no_model_is_counted_and_names_no_model
  Scenario: A call with no model names no model
    Given a served call whose model is empty
    When verdryx reads which models served the agent
    Then it is counted apart and no model named "" appears
