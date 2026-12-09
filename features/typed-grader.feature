Feature: A typed verdict from typryx, and the human label back to it

  @decided 2026-09-25: verdryx is the first consumer of typryx. A grader
  asks typryx a typed question about each output instead of asking a
  priced judge for a number in prose, it is used only when the caller
  names a typryx address, and where an eval case already carries a human
  label that label goes back to typryx so its calibration can be scored.

  @decided 2026-09-25: an unanswered typed case is counted apart with its
  reason, gets no score and is never a zero, and the run is saved with
  that count shown beside the mean. An eval run used to fail whole on one
  unanswered case (measured through a local backend: 3 of 60 asks come
  back unanswered every time, so a 60-case run could never complete, and
  labels already posted for earlier cases stayed in typryx's ledger while
  the run itself was thrown away); a refusal or an unreachable typryx is a
  different fact -- an infrastructure failure, not a verdict -- and still
  fails the run.

  # @test:test_build_graders_no_typed_client_means_no_typed_grader
  Scenario: Nobody gets the typed grader without asking for it
    Given verdryx builds its graders with no typryx address
    Then there is no typed grader among them

  # @test:test_typed_grader_noul_value_is_the_probability_typryx_gave
  Scenario: A typed verdict is the probability typryx gave
    Given a typed eval case and a typryx that answers yes with 0.8
    When verdryx grades the case
    Then the score is 0.8

  # @test:test_typed_grader_sends_only_task_and_final_answer
  Scenario: Only the task and the answer leave verdryx
    Given a typed eval case
    When verdryx asks typryx about it
    Then the state it sends holds the task and the final answer and nothing else

  # @test:test_eval_command_typed_unanswered_case_is_counted_not_fatal_and_run_saved
  Scenario: An unanswered verdict is not a zero
    Given typryx answers unanswered for one case of a run
    When verdryx grades the run
    Then that case has no score and is counted as unanswered with its reason
    And the run is saved and its mean is taken over the answered cases only

  # @test:test_eval_command_typed_all_unanswered_run_has_no_mean_and_cannot_baseline
  Scenario: A run nobody could answer has no mean
    Given typryx answers unanswered for every case of a run
    When verdryx grades the run
    Then the run reports its mean as unmeasured rather than as zero
    And it cannot become a baseline

  # @test:test_eval_command_typed_refusal_still_fails_the_run_and_saves_nothing
  Scenario: A refusal is not an unanswered verdict
    Given typryx refuses a request
    When verdryx grades the run
    Then the run fails naming the status and code, and nothing is saved

  # @test:test_typed_grader_posts_noul_human_label_as_outcome
  Scenario: A human label reaches typryx calibration
    Given a typed eval case whose expected value is true
    When verdryx grades the case
    Then typryx receives that label as the truth for the same answer

  # @test:test_typed_grader_label_that_does_not_fit_noul_is_never_posted
  Scenario: A label that does not fit the question is never sent
    Given a typed eval case whose expected value is not a yes or a no
    When verdryx grades the case against a yes-or-no template
    Then nothing is posted to typryx as an outcome and the case fails

  # @test:test_typryx_error_names_status_and_code_not_the_key
  Scenario: The key never appears on a command line or in an error
    Given verdryx is given a typryx key file
    When typryx refuses a request
    Then the error names the status and typryx's code and not the key

  # @test:test_typryx_client_timeout_says_typryx_did_not_answer_in_time_not_that_it_is_unreachable
  Scenario: A slow typryx is not an unreachable one
    Given a typryx that takes the request and keeps it
    When verdryx waits for its answer longer than it is willing to
    Then the error says typryx did not answer within that many seconds
    And it does not say typryx could not be reached

  # @test:test_eval_command_typed_timeout_flag_bounds_the_wait_and_says_slow_not_unreachable
  Scenario: The wait for typryx is the operator's to set
    Given a typryx that takes the request and keeps it
    When verdryx grades a typed case with a short typed timeout
    Then the run ends after that wait with the error naming the typed timeout flag

  # @test:test_eval_command_typed_timeout_must_be_a_positive_number
  Scenario: A wait that is not a positive number is refused
    Given a typed timeout of zero, a negative number or a word
    When verdryx reads its arguments
    Then it refuses the argument by name before any request is made

  @decided 2026-12-09: a judged case can be graded by typryx's typed
  templates, which answer with a distribution over declared labels, instead
  of a number in prose; the served model is kept with every typed score;
  without typryx a judged case keeps the one declared score line. verdryx
  never chooses typryx's backend (stub, openai-logprobs or jev).

  # @test:test_a_typed_case_asks_the_template_it_names
  Scenario: One eval set asks both templates, case by case
    Given a typed case that names the template eval.answer_quality
    When verdryx asks typryx about it
    Then the question goes to eval.answer_quality and not to the default

  # @test:test_a_typed_template_on_a_case_typryx_never_grades_is_refused
  Scenario: A template on a case typryx never grades is refused
    Given an exact-match case that names a typryx template
    When the eval set is read
    Then it is refused, because typryx would never be asked about that case

  # @test:test_judge_via_typed_grades_a_judged_case_with_answer_quality
  Scenario: A judged case graded through typryx asks how complete the answer is
    Given verdryx is told to grade judged cases through typryx
    When a judged case is graded
    Then typryx's eval.answer_quality is asked with the task and the answer only
    And the score is the probability-weighted level, not a number read from text

  # @test:test_without_judge_via_typed_a_judged_case_reads_the_declared_line
  Scenario: Without that choice a judged case keeps the declared score line
    Given verdryx has a typryx address but is not told to grade judged cases through it
    When a judged case is graded
    Then the LLM judge grades it and typryx is not asked

  # @test:test_eval_judge_via_typed_without_typed_url_dies_naming_both_flags
  Scenario: Grading judged cases through typryx needs a typryx
    Given verdryx is told to grade judged cases through typryx and given no typryx address
    When the eval starts
    Then it stops naming both flags, rather than quietly using the LLM judge

  # @test:test_the_store_keeps_what_served_each_typed_score
  Scenario: Every typed score keeps what served it
    Given typryx answers with its backend, its model, the template version and a distribution
    When the run is saved and read back
    Then each typed score carries those four, and a deterministic score carries none

  # @test:test_a_typed_answer_that_does_not_say_what_served_it_records_no_model
  Scenario: A model typryx did not name is not filled in
    Given typryx answers without naming its backend or model
    When the case is graded
    Then the score records no model, rather than a guessed one

  # @test:test_eval_says_so_when_the_served_model_changed_inside_one_run
  Scenario: A run whose verdicts came from two models says so
    Given typryx serves one case of a run with one model and the next with another
    When the run is printed
    Then each served model is named with its share of the typed verdicts
    And the run says its served model changed during the run

  # @test:test_a_judged_case_graded_through_typryx_posts_no_label
  Scenario: A judged case's reference answer is never sent as a label
    Given a judged case with a reference answer, graded through typryx
    When verdryx grades it
    Then typryx is asked and no outcome is posted

  # @test:test_a_score_answer_whose_levels_cannot_give_a_value_is_unanswered
  Scenario: A score answer with a gap in its levels is not a score
    Given typryx answers a score template with levels that skip one, or that sum past one
    When verdryx grades the case
    Then the case is unanswered with its reason, never a number
