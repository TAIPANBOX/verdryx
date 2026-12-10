Feature: The price book verdryx prices a judge with is tokenfuse's, tiers included

  @decided 2026-10-13: the built-in price tables are brought to the
  providers' current official prices in the same wave across the estate,
  and verdryx's copy of tokenfuse's price book follows tokenfuse's. That
  wave also made tokenfuse price a vendor's prompt-length tier for real
  (its invariant 99): a call whose prompt is above a model's threshold is
  priced whole at the long rate. A mirror that carried only the base rows
  would price every long judge call at the short rate.

  # @test:test_price_book_default_entry_matches_tokenfuse_pricebook
  Scenario: Every row is tokenfuse's published row
    Given tokenfuse's published price book at the commit this mirror names
    When verdryx looks up any model it lists
    Then it holds the same four rates

  # @test:test_price_book_default_long_context_matches_tokenfuse_pricebook
  Scenario: Every long-prompt tier is tokenfuse's published tier
    Given tokenfuse's published long-prompt tiers at the same commit
    When verdryx looks up a model's tier
    Then it holds the same threshold and the same four rates

  # @test:test_price_book_default_haiku_5_5_is_priced_by_prompt_length
  Scenario: A short and a long Claude Haiku 5.5 call are priced at their own rates
    Given a judge call on Claude Haiku 5.5 with 1000 input and 500 output tokens
    Then it costs 0.00035 USD, where it used to be priced at the fallback
    And a call with 150000 input and 1000 output tokens costs 0.0775 USD at the long rate

  # @test:test_cache_reads_and_writes_count_toward_the_prompt
  Scenario: Cache reads and writes count toward the prompt's length
    Given a tiered model with a threshold of 100000 prompt tokens
    When a call sends 40000 input, 40000 cache read and 20001 cache write tokens
    Then the whole call is priced at the long rate

  # @test:test_openrouter_openai_id_is_priced_at_the_openai_row
  Scenario: An OpenRouter openai/ name is priced at the row of the OpenAI model it names
    Given an OpenAI model sold under OpenRouter's openai/ name
    When verdryx looks up that name
    Then it holds the same four rates and the same long-prompt tier as the OpenAI name

  # @test:test_price_book_default_schedule_matches_tokenfuse_pricebook
  # @test:test_a_call_is_priced_at_its_own_date
  Scenario: A call is priced at its own date, as tokenfuse's dated schedule has it
    Given tokenfuse's published schedule, 3.8 Flash at 0.75 until 2026-12-31 and 1.50 from 2027-01-01
    When verdryx prices a call of 1M input tokens on 2026-12-30 and on 2027-01-02
    Then it costs 0.75 and 1.50
    And a call from 10:00 UTC on 2026-12-31, when the date has begun somewhere, pays the dearer 1.50

  # @test:test_price_book_default_reroutes_match_tokenfuse_pricebook
  # @test:test_a_rerouted_id_is_priced_as_the_model_serving_it_that_day
  # @test:test_a_reroute_between_rates_pays_the_dearer_side_in_its_window
  Scenario: A retired id the vendor serves with another model is priced as that model
    Given tokenfuse's published reroutes, gemini-3.7-flash and gemini-2.5-pro served by 3.8 Flash
    When verdryx prices a call to either on 2027-01-02
    Then it costs what 3.8 Flash costs that day
    And inside a reroute's window the call pays the dearer of the two rows

  # @test:test_price_at_charges_what_tokenfuse_charges
  # @test:test_a_chain_past_tokenfuses_depth_is_priced_at_the_dearest_row
  Scenario: verdryx charges what tokenfuse charges on the same inputs
    Given the calls tokenfuse's own tests price, Vertex AI's 3.8 and 3.7 Flash at 0.825 until 10:00 UTC on 2026-12-31 and 1.65 after
    When verdryx prices each at the same instant
    Then it charges what tokenfuse charges
    And a reroute chain past tokenfuse's four hops is priced at the dearest row visited, as tokenfuse prices it

  # @test:test_an_operators_row_is_the_price_on_every_date
  # @test:test_a_schedule_tokenfuse_refuses_is_refused
  Scenario: A row set again is the price on every date
    Given the default book with gemini-3.8-flash set again at 5.00
    When verdryx prices a call to it in 2027
    Then it costs 5.00, the dated step and any reroute or long-prompt tier dropped as tokenfuse drops them
    And a schedule tokenfuse refuses, no steps, two on one day or a step without the row's tier, is refused

  # @test:test_anthropic_adapter_prices_a_call_at_its_own_date
  Scenario: A judge call is priced at the date it was made
    Given a model whose row steps from 1.00 to 2.00 on 2027-01-01
    When the Anthropic adapter makes a call on 2026-12-30 and another on 2027-01-02
    Then the first costs 1.00 and the second 2.00
