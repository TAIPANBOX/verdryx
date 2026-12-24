"""Tests for verdryx.pricing.

The `PriceBook.default()` numbers are a direct port of tokenfuse's
`crates/gateway/src/pricebook.rs` `default_price_book()`; several tests here
mirror that file's own `#[cfg(test)]` module (haiku's sane-range check, the
opus/fallback conservatism check, and the "resolves by exact match, not
fallback" check) so a units mistake or a copy-paste slip shows up on the
Python side the same way tokenfuse catches it on the Rust side.
"""

from __future__ import annotations

from datetime import date, datetime

import pytest

from verdryx.pricing import LongContext, ModelPrice, PriceBook, PriceStep

# ------------------------------------------------------------------
# ModelPrice.cost_usd
# ------------------------------------------------------------------


def test_model_price_cost_usd_sums_all_four_token_kinds() -> None:
    # Same figures as tokenfuse_core::pricing's own `sonnet()` test fixture:
    # input 3, output 15, cache read 0.3, cache write 3.75 (USD/Mtok).
    price = ModelPrice(3.0, 15.0, 0.30, 3.75)
    cost = price.cost_usd(
        input_tokens=1_000_000,
        output_tokens=1_000_000,
        cache_read_tokens=1_000_000,
        cache_write_tokens=1_000_000,
    )
    assert cost == pytest.approx(22.05)


def test_model_price_cost_usd_defaults_cache_tokens_to_zero() -> None:
    price = ModelPrice(3.0, 15.0, 0.30, 3.75)
    assert price.cost_usd(input_tokens=1_000_000, output_tokens=0) == pytest.approx(3.0)


def test_model_price_cache_read_is_cheaper_than_fresh_input() -> None:
    price = ModelPrice(3.0, 15.0, 0.30, 3.75)
    cached = price.cost_usd(input_tokens=0, output_tokens=0, cache_read_tokens=1_000_000)
    fresh = price.cost_usd(input_tokens=1_000_000, output_tokens=0)
    assert cached < fresh
    assert cached == pytest.approx(0.30)


def test_model_price_cost_usd_large_token_counts_do_not_misbehave() -> None:
    price = ModelPrice(15.0, 75.0)
    # 5e9 tokens * $15/Mtok = $75,000.
    assert price.cost_usd(input_tokens=5_000_000_000, output_tokens=0) == pytest.approx(75_000.0)


# ------------------------------------------------------------------
# PriceBook: construction, exact match, fallback
# ------------------------------------------------------------------


def test_price_book_starts_empty() -> None:
    book = PriceBook()
    assert not book.is_known("anything")
    assert book.lookup("anything") is None


def test_price_book_with_price_returns_self_for_chaining() -> None:
    book = PriceBook()
    result = book.with_price("m", ModelPrice(1.0, 2.0))
    assert result is book


def test_price_book_with_fallback_returns_self_for_chaining() -> None:
    book = PriceBook()
    result = book.with_fallback(ModelPrice(1.0, 2.0))
    assert result is book


def test_price_book_exact_match_prices_a_known_model() -> None:
    book = PriceBook().with_price("m", ModelPrice(3.0, 15.0))
    assert book.is_known("m")
    # 1000 input * 3.0/1e6 + 500 output * 15.0/1e6 = 0.003 + 0.0075 = 0.0105
    assert book.price("m", input_tokens=1000, output_tokens=500) == pytest.approx(0.0105)


def test_price_book_unknown_model_without_fallback_raises() -> None:
    book = PriceBook().with_price("known", ModelPrice(1.0, 2.0))
    with pytest.raises(ValueError, match="no price for"):
        book.price("mystery-model", input_tokens=100, output_tokens=100)


def test_price_book_unknown_model_with_fallback_resolves_via_fallback() -> None:
    book = (
        PriceBook()
        .with_price("known", ModelPrice(1.0, 2.0))
        .with_fallback(ModelPrice(15.0, 75.0, 1.5, 18.75))
    )
    assert book.is_known("known")
    assert not book.is_known("mystery-model")
    # Fallback still resolves a price rather than raising.
    assert book.price("mystery-model", input_tokens=1_000_000, output_tokens=0) == pytest.approx(
        15.0
    )


# ------------------------------------------------------------------
# PriceBook.default(): mirrors tokenfuse's default_price_book() numbers
# ------------------------------------------------------------------

#: (model, input_per_mtok, output_per_mtok, cache_read_per_mtok,
#: cache_write_per_mtok), every row of tokenfuse's published price book,
#: `contracts/tokenfuse-constants.json` `price_book.models` as tokenfuse
#: v1.36.0 carries it (TAIPANBOX/tokenfuse#634, 2026-12-24), in the artifact's own order (sorted by
#: model id). Converted from integer micro-USD per Mtok to USD per Mtok.
#: estate-gates' C3 compares the same four rates against the same artifact;
#: this list is the copy a verdryx test run can see without that repository.
_EXPECTED_DEFAULT_ENTRIES = [
    ("amazon.nova-2-lite-v1:0", 0.429, 3.597, 0.10725, 0.00),
    ("amazon.nova-lite-v1:0", 0.078, 0.312, 0.0195, 0.00),
    ("amazon.nova-micro-v1:0", 0.046, 0.184, 0.0115, 0.00),
    ("amazon.nova-pro-v1:0", 1.05, 4.20, 0.2625, 0.00),
    ("anthropic.claude-fable-5", 11.00, 55.00, 1.10, 13.75),
    ("anthropic.claude-fable-5-1", 11.00, 55.00, 0.275, 13.75),
    ("anthropic.claude-fable-5-2", 8.80, 44.00, 0.22, 11.00),
    ("anthropic.claude-haiku-4-5", 1.10, 5.50, 0.11, 1.375),
    ("anthropic.claude-haiku-4-5-20251001-v1:0", 1.10, 5.50, 0.11, 1.375),
    ("anthropic.claude-haiku-5-5", 0.11, 0.55, 0.011, 0.1375),
    ("anthropic.claude-opus-4-5-20251101-v1:0", 5.50, 27.50, 0.55, 6.875),
    ("anthropic.claude-opus-4-6-v1", 5.50, 27.50, 0.55, 6.875),
    ("anthropic.claude-opus-4-7", 5.50, 27.50, 0.55, 6.875),
    ("anthropic.claude-opus-4-8", 5.50, 27.50, 0.55, 6.875),
    ("anthropic.claude-opus-5", 5.50, 27.50, 0.55, 6.875),
    ("anthropic.claude-opus-5-5", 4.40, 22.00, 0.22, 5.50),
    ("anthropic.claude-opus-5-6", 4.40, 22.00, 0.22, 5.50),
    ("anthropic.claude-sonnet-4-5-20250929-v1:0", 3.30, 16.50, 0.33, 4.125),
    ("anthropic.claude-sonnet-4-6", 3.30, 16.50, 0.33, 4.125),
    ("anthropic.claude-sonnet-5", 2.20, 11.00, 0.22, 2.75),
    ("anthropic.claude-sonnet-5-5", 2.20, 11.00, 0.11, 2.75),
    ("anthropic.claude-sonnet-5-6", 2.20, 11.00, 0.11, 2.75),
    ("anthropic/claude-fable-5", 10.00, 50.00, 1.00, 12.50),
    ("anthropic/claude-fable-5.1", 10.00, 50.00, 0.25, 12.50),
    ("anthropic/claude-fable-5.2", 8.00, 40.00, 0.20, 10.00),
    ("anthropic/claude-haiku-5.5", 0.10, 0.50, 0.01, 0.125),
    ("anthropic/claude-opus-4.5", 5.00, 25.00, 0.50, 6.25),
    ("anthropic/claude-opus-4.6", 5.00, 25.00, 0.50, 6.25),
    ("anthropic/claude-opus-4.7", 5.00, 25.00, 0.50, 6.25),
    ("anthropic/claude-opus-4.8", 5.00, 25.00, 0.50, 6.25),
    ("anthropic/claude-opus-5", 5.00, 25.00, 0.50, 6.25),
    ("anthropic/claude-opus-5.5", 4.00, 20.00, 0.20, 5.00),
    ("anthropic/claude-opus-5.6", 4.00, 20.00, 0.20, 5.00),
    ("anthropic/claude-sonnet-4.6", 3.00, 15.00, 0.30, 3.75),
    ("anthropic/claude-sonnet-5", 2.00, 10.00, 0.20, 2.50),
    ("anthropic/claude-sonnet-5.5", 2.00, 10.00, 0.10, 2.50),
    ("anthropic/claude-sonnet-5.6", 2.00, 10.00, 0.10, 2.50),
    ("apac.anthropic.claude-opus-4-6-v1", 5.50, 27.50, 0.55, 6.875),
    ("au.anthropic.claude-fable-5", 11.00, 55.00, 1.10, 13.75),
    ("au.anthropic.claude-fable-5-1", 11.00, 55.00, 0.275, 13.75),
    ("au.anthropic.claude-fable-5-2", 8.80, 44.00, 0.22, 11.00),
    ("au.anthropic.claude-haiku-5-5", 0.11, 0.55, 0.011, 0.1375),
    ("au.anthropic.claude-opus-5", 5.50, 27.50, 0.55, 6.875),
    ("au.anthropic.claude-opus-5-5", 4.40, 22.00, 0.22, 5.50),
    ("au.anthropic.claude-sonnet-5", 2.20, 11.00, 0.22, 2.75),
    ("au.anthropic.claude-sonnet-5-5", 2.20, 11.00, 0.11, 2.75),
    ("claude-fable-5", 10.00, 50.00, 1.00, 12.50),
    ("claude-fable-5-1", 10.00, 50.00, 0.25, 12.50),
    ("claude-fable-5-2", 8.00, 40.00, 0.20, 10.00),
    ("claude-fable-5-2-fast", 16.00, 80.00, 0.40, 20.00),
    ("claude-haiku", 0.80, 4.00, 0.08, 1.00),
    ("claude-haiku-4-5", 1.00, 5.00, 0.10, 1.25),
    ("claude-haiku-4-5-20251001", 1.00, 5.00, 0.10, 1.25),
    ("claude-haiku-4-5@20251001", 1.10, 5.50, 0.11, 1.375),
    ("claude-haiku-5-5", 0.10, 0.50, 0.01, 0.125),
    ("claude-mythos-5-2-fast", 16.00, 80.00, 0.40, 20.00),
    ("claude-opus-4-5", 5.00, 25.00, 0.50, 6.25),
    ("claude-opus-4-5-20251101", 5.00, 25.00, 0.50, 6.25),
    ("claude-opus-4-5@20251101", 5.50, 27.50, 0.55, 6.875),
    ("claude-opus-4-6", 5.00, 25.00, 0.50, 6.25),
    ("claude-opus-4-7", 5.00, 25.00, 0.50, 6.25),
    ("claude-opus-4-8", 5.00, 25.00, 0.50, 6.25),
    ("claude-opus-5", 5.00, 25.00, 0.50, 6.25),
    ("claude-opus-5-5", 4.00, 20.00, 0.20, 5.00),
    ("claude-opus-5-6", 4.00, 20.00, 0.20, 5.00),
    ("claude-sonnet", 3.00, 15.00, 0.30, 3.75),
    ("claude-sonnet-4-5", 3.00, 15.00, 0.30, 3.75),
    ("claude-sonnet-4-5-20250929", 3.00, 15.00, 0.30, 3.75),
    ("claude-sonnet-4-5@20250929", 3.30, 16.50, 0.33, 4.125),
    ("claude-sonnet-4-6", 3.00, 15.00, 0.30, 3.75),
    ("claude-sonnet-5", 2.00, 10.00, 0.20, 2.50),
    ("claude-sonnet-5-5", 2.00, 10.00, 0.10, 2.50),
    ("claude-sonnet-5-6", 2.00, 10.00, 0.10, 2.50),
    ("deepseek-flash", 0.30, 1.20, 0.006, 0.30),
    ("deepseek-v4-flash", 0.30, 1.20, 0.006, 0.30),
    ("deepseek-v4-flash-vision-exp", 0.30, 1.20, 0.006, 0.30),
    ("deepseek-v4-pro", 1.32, 3.96, 0.044, 1.32),
    ("eu.amazon.nova-2-lite-v1:0", 0.429, 3.597, 0.10725, 0.00),
    ("eu.amazon.nova-lite-v1:0", 0.078, 0.312, 0.0195, 0.00),
    ("eu.amazon.nova-micro-v1:0", 0.046, 0.184, 0.0115, 0.00),
    ("eu.amazon.nova-pro-v1:0", 1.05, 4.20, 0.2625, 0.00),
    ("eu.anthropic.claude-fable-5", 11.00, 55.00, 1.10, 13.75),
    ("eu.anthropic.claude-fable-5-1", 11.00, 55.00, 0.275, 13.75),
    ("eu.anthropic.claude-fable-5-2", 8.80, 44.00, 0.22, 11.00),
    ("eu.anthropic.claude-haiku-4-5-20251001-v1:0", 1.10, 5.50, 0.11, 1.375),
    ("eu.anthropic.claude-haiku-5-5", 0.11, 0.55, 0.011, 0.1375),
    ("eu.anthropic.claude-opus-4-5-20251101-v1:0", 5.50, 27.50, 0.55, 6.875),
    ("eu.anthropic.claude-opus-4-6-v1", 5.50, 27.50, 0.55, 6.875),
    ("eu.anthropic.claude-opus-5", 5.50, 27.50, 0.55, 6.875),
    ("eu.anthropic.claude-opus-5-5", 4.40, 22.00, 0.22, 5.50),
    ("eu.anthropic.claude-sonnet-4-5-20250929-v1:0", 3.30, 16.50, 0.33, 4.125),
    ("eu.anthropic.claude-sonnet-4-6", 3.30, 16.50, 0.33, 4.125),
    ("eu.anthropic.claude-sonnet-5", 2.20, 11.00, 0.22, 2.75),
    ("eu.anthropic.claude-sonnet-5-5", 2.20, 11.00, 0.11, 2.75),
    ("gemini-2.5-flash", 0.30, 2.50, 0.03, 0.30),
    ("gemini-2.5-flash-lite", 0.10, 0.40, 0.01, 0.10),
    ("gemini-2.5-pro", 0.75, 3.75, 0.075, 0.75),
    ("gemini-3.1-flash-lite", 0.25, 1.50, 0.025, 0.25),
    ("gemini-3.1-pro-preview", 2.00, 12.00, 0.20, 2.00),
    ("gemini-3.5-flash", 0.75, 3.75, 0.075, 0.75),
    ("gemini-3.5-flash-lite", 0.30, 2.50, 0.03, 0.30),
    ("gemini-3.6-flash", 0.75, 3.75, 0.075, 0.75),
    ("gemini-3.7-flash", 0.75, 3.75, 0.075, 0.75),
    ("gemini-3.8-flash", 0.75, 3.75, 0.075, 0.75),
    ("gemini-4-argon", 4.00, 20.00, 0.20, 4.00),
    ("gemini-4-carbon", 4.00, 20.00, 0.20, 4.00),
    ("gemini-4-hydrogen", 1.50, 7.50, 0.075, 1.50),
    ("gemini-4-neon", 3.00, 15.00, 0.15, 3.00),
    ("glm-5.1", 1.40, 4.40, 0.26, 1.40),
    ("glm-5.3", 1.40, 4.40, 0.26, 1.40),
    ("global.amazon.nova-2-lite-v1:0", 0.39, 3.27, 0.0975, 0.00),
    ("global.anthropic.claude-fable-5", 10.00, 50.00, 1.00, 12.50),
    ("global.anthropic.claude-fable-5-1", 10.00, 50.00, 0.25, 12.50),
    ("global.anthropic.claude-fable-5-2", 8.00, 40.00, 0.20, 10.00),
    ("global.anthropic.claude-haiku-4-5-20251001-v1:0", 1.00, 5.00, 0.10, 1.25),
    ("global.anthropic.claude-haiku-5-5", 0.10, 0.50, 0.01, 0.125),
    ("global.anthropic.claude-opus-4-5-20251101-v1:0", 5.00, 25.00, 0.50, 6.25),
    ("global.anthropic.claude-opus-4-6-v1", 5.00, 25.00, 0.50, 6.25),
    ("global.anthropic.claude-opus-5", 5.00, 25.00, 0.50, 6.25),
    ("global.anthropic.claude-opus-5-5", 4.00, 20.00, 0.20, 5.00),
    ("global.anthropic.claude-opus-5-6", 4.00, 20.00, 0.20, 5.00),
    ("global.anthropic.claude-sonnet-4-5-20250929-v1:0", 3.00, 15.00, 0.30, 3.75),
    ("global.anthropic.claude-sonnet-4-6", 3.00, 15.00, 0.30, 3.75),
    ("global.anthropic.claude-sonnet-5", 2.00, 10.00, 0.20, 2.50),
    ("global.anthropic.claude-sonnet-5-5", 2.00, 10.00, 0.10, 2.50),
    ("global.anthropic.claude-sonnet-5-6", 2.00, 10.00, 0.10, 2.50),
    ("global.openai.gpt-5.4", 2.75, 16.50, 0.275, 2.75),
    ("global.openai.gpt-5.5", 5.50, 33.00, 0.55, 5.50),
    ("global.openai.gpt-5.6-cyber", 12.50, 75.00, 1.25, 15.625),
    ("global.openai.gpt-5.6-luna", 0.20, 1.20, 0.02, 0.25),
    ("global.openai.gpt-5.6-sol", 5.00, 30.00, 0.50, 6.25),
    ("global.openai.gpt-5.6-terra", 2.00, 12.00, 0.20, 2.50),
    ("global.openai.gpt-6-astra", 10.00, 50.00, 1.00, 12.50),
    ("global.openai.gpt-6-cyber", 20.00, 100.00, 2.00, 25.00),
    ("global.openai.gpt-6-luna", 0.10, 0.50, 0.01, 0.125),
    ("global.openai.gpt-6-sol", 2.00, 10.00, 0.20, 2.50),
    ("global.openai.gpt-6.1-sol", 2.00, 10.00, 0.10, 2.50),
    ("global.openai.gpt-6.1-terra", 1.00, 5.00, 0.05, 1.25),
    ("global.openai.gpt-6.2-astra", 8.00, 40.00, 0.40, 10.00),
    ("global.openai.gpt-6.2-cyber", 40.00, 200.00, 2.00, 50.00),
    ("global.openai.gpt-6.2-sol", 2.00, 10.00, 0.10, 2.50),
    ("global.openai.gpt-6.3-astra", 8.00, 40.00, 0.40, 10.00),
    ("global.openai.gpt-daybreak-blue-5.6-sol", 5.00, 30.00, 0.50, 6.25),
    ("global.openai.gpt-daybreak-blue-6-luna", 0.10, 0.50, 0.01, 0.125),
    ("global.openai.gpt-daybreak-blue-6-sol", 2.00, 10.00, 0.20, 2.50),
    ("google/gemini-2.5-flash", 0.30, 2.50, 0.03, 0.30),
    ("google/gemini-2.5-flash-lite", 0.10, 0.40, 0.01, 0.10),
    ("google/gemini-2.5-pro", 1.25, 10.00, 0.125, 1.25),
    ("google/gemini-3.1-flash-lite", 0.275, 1.65, 0.0275, 0.275),
    ("google/gemini-3.1-pro-preview", 2.00, 12.00, 0.20, 2.00),
    ("google/gemini-3.5-flash", 1.65, 9.90, 0.165, 1.65),
    ("google/gemini-3.5-flash-lite", 0.33, 2.75, 0.033, 0.33),
    ("google/gemini-3.6-flash", 0.825, 4.125, 0.0825, 0.825),
    ("google/gemini-3.7-flash", 0.825, 4.125, 0.0825, 0.825),
    ("google/gemini-3.8-flash", 0.825, 4.125, 0.0825, 0.825),
    ("google/gemini-3.8-flash-cyber", 1.65, 8.25, 0.165, 1.65),
    ("google/gemini-4-argon", 4.40, 22.00, 0.22, 4.40),
    ("google/gemini-4-carbon", 4.40, 22.00, 0.22, 4.40),
    ("google/gemini-4-hydrogen", 1.65, 8.25, 0.0825, 1.65),
    ("google/gemini-4-neon", 3.30, 16.50, 0.165, 3.30),
    ("gpt", 2.50, 10.00, 0.25, 3.125),
    ("gpt-4.1", 2.00, 8.00, 0.50, 2.00),
    ("gpt-4.1-mini", 0.40, 1.60, 0.10, 0.40),
    ("gpt-4.1-nano", 0.10, 0.40, 0.025, 0.10),
    ("gpt-4o", 2.50, 10.00, 1.25, 2.50),
    ("gpt-4o-mini", 0.15, 0.60, 0.075, 0.15),
    ("gpt-5.2-pro", 21.00, 168.00, 21.00, 21.00),
    ("gpt-5.4", 2.50, 15.00, 0.25, 2.50),
    ("gpt-5.4-mini", 0.75, 4.50, 0.075, 0.75),
    ("gpt-5.4-pro", 30.00, 180.00, 30.00, 30.00),
    ("gpt-5.5", 5.00, 30.00, 0.50, 5.00),
    ("gpt-5.5-pro", 30.00, 180.00, 30.00, 30.00),
    ("gpt-5.6-cyber", 12.50, 75.00, 1.25, 15.625),
    ("gpt-5.6-luna", 0.20, 1.20, 0.02, 0.25),
    ("gpt-5.6-sol", 5.00, 30.00, 0.50, 6.25),
    ("gpt-5.6-terra", 2.00, 12.00, 0.20, 2.50),
    ("gpt-6-astra", 10.00, 50.00, 1.00, 12.50),
    ("gpt-6-astra-healthcare", 10.00, 50.00, 1.00, 12.50),
    ("gpt-6-astra-law", 10.00, 50.00, 1.00, 12.50),
    ("gpt-6-cyber", 20.00, 100.00, 2.00, 25.00),
    ("gpt-6-luna", 0.10, 0.50, 0.01, 0.125),
    ("gpt-6-rosalind", 10.00, 50.00, 1.00, 12.50),
    ("gpt-6-sol", 2.00, 10.00, 0.20, 2.50),
    ("gpt-6.1-sol", 2.00, 10.00, 0.10, 2.50),
    ("gpt-6.1-terra", 1.00, 5.00, 0.05, 1.25),
    ("gpt-6.2-astra", 8.00, 40.00, 0.40, 10.00),
    ("gpt-6.2-astra-healthcare", 8.00, 40.00, 0.40, 10.00),
    ("gpt-6.2-astra-law", 8.00, 40.00, 0.40, 10.00),
    ("gpt-6.2-cyber", 40.00, 200.00, 2.00, 50.00),
    ("gpt-6.2-sol", 2.00, 10.00, 0.10, 2.50),
    ("gpt-6.3-astra", 8.00, 40.00, 0.40, 10.00),
    ("gpt-6.3-astra-healthcare", 8.00, 40.00, 0.40, 10.00),
    ("gpt-6.3-astra-law", 8.00, 40.00, 0.40, 10.00),
    ("in.anthropic.claude-sonnet-5-6", 2.20, 11.00, 0.11, 2.75),
    ("in.openai.gpt-5.6-luna", 0.22, 1.32, 0.022, 0.275),
    ("in.openai.gpt-5.6-terra", 2.20, 13.20, 0.22, 2.75),
    ("jp.anthropic.claude-fable-5", 11.00, 55.00, 1.10, 13.75),
    ("jp.anthropic.claude-fable-5-1", 11.00, 55.00, 0.275, 13.75),
    ("jp.anthropic.claude-fable-5-2", 8.80, 44.00, 0.22, 11.00),
    ("jp.anthropic.claude-haiku-5-5", 0.11, 0.55, 0.011, 0.1375),
    ("jp.anthropic.claude-opus-4-6-v1", 5.50, 27.50, 0.55, 6.875),
    ("jp.anthropic.claude-opus-5", 5.50, 27.50, 0.55, 6.875),
    ("jp.anthropic.claude-opus-5-5", 4.40, 22.00, 0.22, 5.50),
    ("jp.anthropic.claude-sonnet-4-5-20250929-v1:0", 3.30, 16.50, 0.33, 4.125),
    ("jp.anthropic.claude-sonnet-4-6", 3.30, 16.50, 0.33, 4.125),
    ("jp.anthropic.claude-sonnet-5", 2.20, 11.00, 0.22, 2.75),
    ("jp.anthropic.claude-sonnet-5-5", 2.20, 11.00, 0.11, 2.75),
    ("kimi-k3", 3.00, 15.00, 0.30, 3.00),
    ("o1", 15.00, 60.00, 7.50, 15.00),
    ("openai.gpt-5.4", 2.75, 16.50, 0.275, 2.75),
    ("openai.gpt-5.5", 5.50, 33.00, 0.55, 5.50),
    ("openai.gpt-5.6-cyber", 13.75, 82.50, 1.375, 17.1875),
    ("openai.gpt-5.6-luna", 0.22, 1.32, 0.022, 0.275),
    ("openai.gpt-5.6-sol", 5.50, 33.00, 0.55, 6.875),
    ("openai.gpt-5.6-terra", 2.20, 13.20, 0.22, 2.75),
    ("openai.gpt-6-astra", 11.00, 55.00, 1.10, 13.75),
    ("openai.gpt-6-cyber", 22.00, 110.00, 2.20, 27.50),
    ("openai.gpt-6-luna", 0.11, 0.55, 0.011, 0.1375),
    ("openai.gpt-6-sol", 2.20, 11.00, 0.22, 2.75),
    ("openai.gpt-6.1-sol", 2.20, 11.00, 0.11, 2.75),
    ("openai.gpt-6.1-terra", 1.10, 5.50, 0.055, 1.375),
    ("openai.gpt-6.2-astra", 8.80, 44.00, 0.44, 11.00),
    ("openai.gpt-6.2-cyber", 44.00, 220.00, 2.20, 55.00),
    ("openai.gpt-6.2-sol", 2.20, 11.00, 0.11, 2.75),
    ("openai.gpt-6.3-astra", 8.80, 44.00, 0.44, 11.00),
    ("openai.gpt-daybreak-blue-5.6-sol", 5.50, 33.00, 0.55, 6.875),
    ("openai.gpt-daybreak-blue-6-luna", 0.11, 0.55, 0.011, 0.1375),
    ("openai.gpt-daybreak-blue-6-sol", 2.20, 11.00, 0.22, 2.75),
    ("openai.gpt-oss-120b", 0.20, 0.79, 0.20, 0.20),
    ("openai.gpt-oss-120b-1:0", 0.20, 0.79, 0.20, 0.20),
    ("openai.gpt-oss-20b", 0.09, 0.40, 0.09, 0.09),
    ("openai.gpt-oss-20b-1:0", 0.09, 0.40, 0.09, 0.09),
    ("openai/gpt-4.1", 2.00, 8.00, 0.50, 2.00),
    ("openai/gpt-4.1-mini", 0.40, 1.60, 0.10, 0.40),
    ("openai/gpt-4.1-nano", 0.10, 0.40, 0.025, 0.10),
    ("openai/gpt-4o", 2.50, 10.00, 1.25, 2.50),
    ("openai/gpt-4o-mini", 0.15, 0.60, 0.075, 0.15),
    ("openai/gpt-5.2-pro", 21.00, 168.00, 21.00, 21.00),
    ("openai/gpt-5.2-pro:batch", 10.50, 84.00, 10.50, 10.50),
    ("openai/gpt-5.4", 2.50, 15.00, 0.25, 2.50),
    ("openai/gpt-5.4-mini", 0.75, 4.50, 0.075, 0.75),
    ("openai/gpt-5.4-pro", 30.00, 180.00, 30.00, 30.00),
    ("openai/gpt-5.4-pro:batch", 15.00, 90.00, 15.00, 15.00),
    ("openai/gpt-5.5", 5.00, 30.00, 0.50, 5.00),
    ("openai/gpt-5.5-pro", 30.00, 180.00, 30.00, 30.00),
    ("openai/gpt-5.5-pro:batch", 15.00, 90.00, 15.00, 15.00),
    ("openai/gpt-5.6-cyber", 12.50, 75.00, 1.25, 15.625),
    ("openai/gpt-5.6-luna", 0.20, 1.20, 0.02, 0.25),
    ("openai/gpt-5.6-sol", 5.00, 30.00, 0.50, 6.25),
    ("openai/gpt-5.6-terra", 2.00, 12.00, 0.20, 2.50),
    ("openai/gpt-6-astra", 10.00, 50.00, 1.00, 12.50),
    ("openai/gpt-6-astra-pro", 10.00, 50.00, 1.00, 12.50),
    ("openai/gpt-6-cyber", 20.00, 100.00, 2.00, 25.00),
    ("openai/gpt-6-luna", 0.10, 0.50, 0.01, 0.125),
    ("openai/gpt-6-sol", 2.00, 10.00, 0.20, 2.50),
    ("openai/gpt-6.1-sol", 2.00, 10.00, 0.10, 2.50),
    ("openai/gpt-6.1-terra", 1.00, 5.00, 0.05, 1.25),
    ("openai/gpt-6.2-astra", 8.00, 40.00, 0.40, 10.00),
    ("openai/gpt-6.2-astra-pro", 8.00, 40.00, 0.40, 10.00),
    ("openai/gpt-6.2-cyber", 40.00, 200.00, 2.00, 50.00),
    ("openai/gpt-6.2-sol", 2.00, 10.00, 0.10, 2.50),
    ("openai/gpt-6.3-astra", 8.00, 40.00, 0.40, 10.00),
    ("openai/o1", 15.00, 60.00, 7.50, 15.00),
    ("us-gov.openai.gpt-5.4", 3.375, 20.25, 0.3375, 3.375),
    ("us-gov.openai.gpt-5.6-cyber", 16.875, 101.25, 1.6875, 21.09375),
    ("us-gov.openai.gpt-5.6-luna", 0.27, 1.62, 0.027, 0.3375),
    ("us-gov.openai.gpt-5.6-terra", 2.70, 16.20, 0.27, 3.375),
    ("us.amazon.nova-2-lite-v1:0", 0.33, 2.75, 0.0825, 0.00),
    ("us.amazon.nova-lite-v1:0", 0.06, 0.24, 0.015, 0.00),
    ("us.amazon.nova-micro-v1:0", 0.035, 0.14, 0.00875, 0.00),
    ("us.amazon.nova-pro-v1:0", 0.80, 3.20, 0.20, 0.00),
    ("us.anthropic.claude-fable-5", 11.00, 55.00, 1.10, 13.75),
    ("us.anthropic.claude-fable-5-1", 11.00, 55.00, 0.275, 13.75),
    ("us.anthropic.claude-fable-5-2", 8.80, 44.00, 0.22, 11.00),
    ("us.anthropic.claude-haiku-4-5-20251001-v1:0", 1.10, 5.50, 0.11, 1.375),
    ("us.anthropic.claude-haiku-5-5", 0.11, 0.55, 0.011, 0.1375),
    ("us.anthropic.claude-opus-4-5-20251101-v1:0", 5.50, 27.50, 0.55, 6.875),
    ("us.anthropic.claude-opus-4-6-v1", 5.50, 27.50, 0.55, 6.875),
    ("us.anthropic.claude-opus-5", 5.50, 27.50, 0.55, 6.875),
    ("us.anthropic.claude-opus-5-5", 4.40, 22.00, 0.22, 5.50),
    ("us.anthropic.claude-opus-5-6", 4.40, 22.00, 0.22, 5.50),
    ("us.anthropic.claude-sonnet-4-5-20250929-v1:0", 3.30, 16.50, 0.33, 4.125),
    ("us.anthropic.claude-sonnet-4-6", 3.30, 16.50, 0.33, 4.125),
    ("us.anthropic.claude-sonnet-5", 2.20, 11.00, 0.22, 2.75),
    ("us.anthropic.claude-sonnet-5-5", 2.20, 11.00, 0.11, 2.75),
    ("us.anthropic.claude-sonnet-5-6", 2.20, 11.00, 0.11, 2.75),
    ("us.openai.gpt-5.4", 2.75, 16.50, 0.275, 2.75),
    ("us.openai.gpt-5.5", 5.50, 33.00, 0.55, 5.50),
    ("us.openai.gpt-5.6-cyber", 13.75, 82.50, 1.375, 17.1875),
    ("us.openai.gpt-5.6-luna", 0.22, 1.32, 0.022, 0.275),
    ("us.openai.gpt-5.6-sol", 5.50, 33.00, 0.55, 6.875),
    ("us.openai.gpt-5.6-terra", 2.20, 13.20, 0.22, 2.75),
    ("us.openai.gpt-6-astra", 11.00, 55.00, 1.10, 13.75),
    ("us.openai.gpt-6-cyber", 22.00, 110.00, 2.20, 27.50),
    ("us.openai.gpt-6-luna", 0.11, 0.55, 0.011, 0.1375),
    ("us.openai.gpt-6-sol", 2.20, 11.00, 0.22, 2.75),
    ("us.openai.gpt-6.1-sol", 2.20, 11.00, 0.11, 2.75),
    ("us.openai.gpt-6.1-terra", 1.10, 5.50, 0.055, 1.375),
    ("us.openai.gpt-6.2-astra", 8.80, 44.00, 0.44, 11.00),
    ("us.openai.gpt-6.2-cyber", 44.00, 220.00, 2.20, 55.00),
    ("us.openai.gpt-6.2-sol", 2.20, 11.00, 0.11, 2.75),
    ("us.openai.gpt-6.3-astra", 8.80, 44.00, 0.44, 11.00),
    ("us.openai.gpt-daybreak-blue-5.6-sol", 5.50, 33.00, 0.55, 6.875),
    ("us.openai.gpt-daybreak-blue-6-luna", 0.11, 0.55, 0.011, 0.1375),
    ("us.openai.gpt-daybreak-blue-6-sol", 2.20, 11.00, 0.22, 2.75),
]


#: (model, above_prompt_tokens, input, output, cache_read, cache_write), every
#: long-prompt tier of tokenfuse's published price book,
#: `price_book.long_context` at the same commit (tokenfuse's invariant 99), in
#: the artifact's order. estate-gates' C3 compares the base rows above and not
#: these, so this list is the only check of the tiers outside tokenfuse.
_EXPECTED_LONG_CONTEXT = [
    ("anthropic.claude-haiku-5-5", 100000, 0.55, 2.75, 0.055, 0.6875),
    ("anthropic/claude-haiku-5.5", 100000, 0.50, 2.50, 0.05, 0.625),
    ("au.anthropic.claude-haiku-5-5", 100000, 0.55, 2.75, 0.055, 0.6875),
    ("claude-haiku-5-5", 100000, 0.50, 2.50, 0.05, 0.625),
    ("eu.anthropic.claude-haiku-5-5", 100000, 0.55, 2.75, 0.055, 0.6875),
    ("gemini-3.1-pro-preview", 200000, 4.00, 18.00, 0.40, 4.00),
    ("global.anthropic.claude-haiku-5-5", 100000, 0.50, 2.50, 0.05, 0.625),
    ("global.openai.gpt-5.4", 272000, 5.50, 24.75, 0.55, 5.50),
    ("global.openai.gpt-5.5", 272000, 11.00, 49.50, 1.10, 11.00),
    ("global.openai.gpt-5.6-cyber", 272000, 25.00, 112.50, 2.50, 31.25),
    ("global.openai.gpt-5.6-luna", 272000, 0.40, 1.80, 0.04, 0.50),
    ("global.openai.gpt-5.6-sol", 272000, 10.00, 45.00, 1.00, 12.50),
    ("global.openai.gpt-5.6-terra", 272000, 4.00, 18.00, 0.40, 5.00),
    ("global.openai.gpt-6-astra", 272000, 20.00, 75.00, 2.00, 25.00),
    ("global.openai.gpt-6-cyber", 272000, 40.00, 150.00, 4.00, 50.00),
    ("global.openai.gpt-6-luna", 272000, 0.20, 0.75, 0.02, 0.25),
    ("global.openai.gpt-6-sol", 272000, 4.00, 15.00, 0.40, 5.00),
    ("global.openai.gpt-6.1-sol", 272000, 4.00, 15.00, 0.20, 5.00),
    ("global.openai.gpt-6.1-terra", 272000, 2.00, 7.50, 0.10, 2.50),
    ("global.openai.gpt-6.2-astra", 272000, 16.00, 60.00, 0.80, 20.00),
    ("global.openai.gpt-6.2-cyber", 272000, 80.00, 300.00, 4.00, 100.00),
    ("global.openai.gpt-6.2-sol", 272000, 4.00, 15.00, 0.20, 5.00),
    ("global.openai.gpt-6.3-astra", 272000, 16.00, 60.00, 0.80, 20.00),
    ("global.openai.gpt-daybreak-blue-5.6-sol", 272000, 10.00, 45.00, 1.00, 12.50),
    ("global.openai.gpt-daybreak-blue-6-luna", 272000, 0.20, 0.75, 0.02, 0.25),
    ("global.openai.gpt-daybreak-blue-6-sol", 272000, 4.00, 15.00, 0.40, 5.00),
    ("google/gemini-2.5-pro", 200000, 2.50, 15.00, 0.25, 2.50),
    ("google/gemini-3.1-pro-preview", 200000, 4.00, 18.00, 0.40, 4.00),
    ("gpt-5.4", 272000, 5.00, 22.50, 0.50, 5.00),
    ("gpt-5.4-pro", 272000, 60.00, 270.00, 60.00, 60.00),
    ("gpt-5.5", 272000, 10.00, 45.00, 1.00, 10.00),
    ("gpt-5.5-pro", 272000, 60.00, 270.00, 60.00, 60.00),
    ("gpt-5.6-cyber", 272000, 25.00, 112.50, 2.50, 31.25),
    ("gpt-5.6-luna", 272000, 0.40, 1.80, 0.04, 0.50),
    ("gpt-5.6-sol", 272000, 10.00, 45.00, 1.00, 12.50),
    ("gpt-5.6-terra", 272000, 4.00, 18.00, 0.40, 5.00),
    ("gpt-6-astra", 272000, 20.00, 75.00, 2.00, 25.00),
    ("gpt-6-astra-healthcare", 272000, 20.00, 75.00, 2.00, 25.00),
    ("gpt-6-astra-law", 272000, 20.00, 75.00, 2.00, 25.00),
    ("gpt-6-cyber", 272000, 40.00, 150.00, 4.00, 50.00),
    ("gpt-6-luna", 272000, 0.20, 0.75, 0.02, 0.25),
    ("gpt-6-rosalind", 272000, 20.00, 75.00, 2.00, 25.00),
    ("gpt-6-sol", 272000, 4.00, 15.00, 0.40, 5.00),
    ("gpt-6.1-sol", 272000, 4.00, 15.00, 0.20, 5.00),
    ("gpt-6.1-terra", 272000, 2.00, 7.50, 0.10, 2.50),
    ("gpt-6.2-astra", 272000, 16.00, 60.00, 0.80, 20.00),
    ("gpt-6.2-astra-healthcare", 272000, 16.00, 60.00, 0.80, 20.00),
    ("gpt-6.2-astra-law", 272000, 16.00, 60.00, 0.80, 20.00),
    ("gpt-6.2-cyber", 272000, 80.00, 300.00, 4.00, 100.00),
    ("gpt-6.2-sol", 272000, 4.00, 15.00, 0.20, 5.00),
    ("gpt-6.3-astra", 272000, 16.00, 60.00, 0.80, 20.00),
    ("gpt-6.3-astra-healthcare", 272000, 16.00, 60.00, 0.80, 20.00),
    ("gpt-6.3-astra-law", 272000, 16.00, 60.00, 0.80, 20.00),
    ("in.openai.gpt-5.6-luna", 272000, 0.44, 1.98, 0.044, 0.55),
    ("in.openai.gpt-5.6-terra", 272000, 4.40, 19.80, 0.44, 5.50),
    ("jp.anthropic.claude-haiku-5-5", 100000, 0.55, 2.75, 0.055, 0.6875),
    ("openai.gpt-5.4", 272000, 5.50, 24.75, 0.55, 5.50),
    ("openai.gpt-5.5", 272000, 11.00, 49.50, 1.10, 11.00),
    ("openai.gpt-5.6-cyber", 272000, 27.50, 123.75, 2.75, 34.375),
    ("openai.gpt-5.6-luna", 272000, 0.44, 1.98, 0.044, 0.55),
    ("openai.gpt-5.6-sol", 272000, 11.00, 49.50, 1.10, 13.75),
    ("openai.gpt-5.6-terra", 272000, 4.40, 19.80, 0.44, 5.50),
    ("openai.gpt-6-astra", 272000, 22.00, 82.50, 2.20, 27.50),
    ("openai.gpt-6-cyber", 272000, 44.00, 165.00, 4.40, 55.00),
    ("openai.gpt-6-luna", 272000, 0.22, 0.825, 0.022, 0.275),
    ("openai.gpt-6-sol", 272000, 4.40, 16.50, 0.44, 5.50),
    ("openai.gpt-6.1-sol", 272000, 4.40, 16.50, 0.22, 5.50),
    ("openai.gpt-6.1-terra", 272000, 2.20, 8.25, 0.11, 2.75),
    ("openai.gpt-6.2-astra", 272000, 17.60, 66.00, 0.88, 22.00),
    ("openai.gpt-6.2-cyber", 272000, 88.00, 330.00, 4.40, 110.00),
    ("openai.gpt-6.2-sol", 272000, 4.40, 16.50, 0.22, 5.50),
    ("openai.gpt-6.3-astra", 272000, 17.60, 66.00, 0.88, 22.00),
    ("openai.gpt-daybreak-blue-5.6-sol", 272000, 11.00, 49.50, 1.10, 13.75),
    ("openai.gpt-daybreak-blue-6-luna", 272000, 0.22, 0.825, 0.022, 0.275),
    ("openai.gpt-daybreak-blue-6-sol", 272000, 4.40, 16.50, 0.44, 5.50),
    ("openai/gpt-5.4", 272000, 5.00, 22.50, 0.50, 5.00),
    ("openai/gpt-5.4-pro", 272000, 60.00, 270.00, 60.00, 60.00),
    ("openai/gpt-5.4-pro:batch", 272000, 30.00, 135.00, 30.00, 30.00),
    ("openai/gpt-5.5", 272000, 10.00, 45.00, 1.00, 10.00),
    ("openai/gpt-5.5-pro", 272000, 60.00, 270.00, 60.00, 60.00),
    ("openai/gpt-5.5-pro:batch", 272000, 30.00, 135.00, 30.00, 30.00),
    ("openai/gpt-5.6-cyber", 272000, 25.00, 112.50, 2.50, 31.25),
    ("openai/gpt-5.6-luna", 272000, 0.40, 1.80, 0.04, 0.50),
    ("openai/gpt-5.6-sol", 272000, 10.00, 45.00, 1.00, 12.50),
    ("openai/gpt-5.6-terra", 272000, 4.00, 18.00, 0.40, 5.00),
    ("openai/gpt-6-astra", 272000, 20.00, 75.00, 2.00, 25.00),
    ("openai/gpt-6-astra-pro", 272000, 20.00, 75.00, 2.00, 25.00),
    ("openai/gpt-6-cyber", 272000, 40.00, 150.00, 4.00, 50.00),
    ("openai/gpt-6-luna", 272000, 0.20, 0.75, 0.02, 0.25),
    ("openai/gpt-6-sol", 272000, 4.00, 15.00, 0.40, 5.00),
    ("openai/gpt-6.1-sol", 272000, 4.00, 15.00, 0.20, 5.00),
    ("openai/gpt-6.1-terra", 272000, 2.00, 7.50, 0.10, 2.50),
    ("openai/gpt-6.2-astra", 272000, 16.00, 60.00, 0.80, 20.00),
    ("openai/gpt-6.2-astra-pro", 272000, 16.00, 60.00, 0.80, 20.00),
    ("openai/gpt-6.2-cyber", 272000, 80.00, 300.00, 4.00, 100.00),
    ("openai/gpt-6.2-sol", 272000, 4.00, 15.00, 0.20, 5.00),
    ("openai/gpt-6.3-astra", 272000, 16.00, 60.00, 0.80, 20.00),
    ("us-gov.openai.gpt-5.4", 272000, 6.75, 30.375, 0.675, 6.75),
    ("us-gov.openai.gpt-5.6-cyber", 272000, 33.75, 151.875, 3.375, 42.1875),
    ("us-gov.openai.gpt-5.6-luna", 272000, 0.54, 2.43, 0.054, 0.675),
    ("us-gov.openai.gpt-5.6-terra", 272000, 5.40, 24.30, 0.54, 6.75),
    ("us.anthropic.claude-haiku-5-5", 100000, 0.55, 2.75, 0.055, 0.6875),
    ("us.openai.gpt-5.4", 272000, 5.50, 24.75, 0.55, 5.50),
    ("us.openai.gpt-5.5", 272000, 11.00, 49.50, 1.10, 11.00),
    ("us.openai.gpt-5.6-cyber", 272000, 27.50, 123.75, 2.75, 34.375),
    ("us.openai.gpt-5.6-luna", 272000, 0.44, 1.98, 0.044, 0.55),
    ("us.openai.gpt-5.6-sol", 272000, 11.00, 49.50, 1.10, 13.75),
    ("us.openai.gpt-5.6-terra", 272000, 4.40, 19.80, 0.44, 5.50),
    ("us.openai.gpt-6-astra", 272000, 22.00, 82.50, 2.20, 27.50),
    ("us.openai.gpt-6-cyber", 272000, 44.00, 165.00, 4.40, 55.00),
    ("us.openai.gpt-6-luna", 272000, 0.22, 0.825, 0.022, 0.275),
    ("us.openai.gpt-6-sol", 272000, 4.40, 16.50, 0.44, 5.50),
    ("us.openai.gpt-6.1-sol", 272000, 4.40, 16.50, 0.22, 5.50),
    ("us.openai.gpt-6.1-terra", 272000, 2.20, 8.25, 0.11, 2.75),
    ("us.openai.gpt-6.2-astra", 272000, 17.60, 66.00, 0.88, 22.00),
    ("us.openai.gpt-6.2-cyber", 272000, 88.00, 330.00, 4.40, 110.00),
    ("us.openai.gpt-6.2-sol", 272000, 4.40, 16.50, 0.22, 5.50),
    ("us.openai.gpt-6.3-astra", 272000, 17.60, 66.00, 0.88, 22.00),
    ("us.openai.gpt-daybreak-blue-5.6-sol", 272000, 11.00, 49.50, 1.10, 13.75),
    ("us.openai.gpt-daybreak-blue-6-luna", 272000, 0.22, 0.825, 0.022, 0.275),
    ("us.openai.gpt-daybreak-blue-6-sol", 272000, 4.40, 16.50, 0.44, 5.50),
]


@pytest.mark.parametrize(
    "model,input_p,output_p,cache_read_p,cache_write_p", _EXPECTED_DEFAULT_ENTRIES
)
def test_price_book_default_entry_matches_tokenfuse_pricebook(
    model: str, input_p: float, output_p: float, cache_read_p: float, cache_write_p: float
) -> None:
    entry = PriceBook.default().lookup(model)
    assert entry == ModelPrice(input_p, output_p, cache_read_p, cache_write_p)


def test_price_book_default_holds_exactly_the_pinned_models() -> None:
    """No row beyond the pinned list and none missing from it. The
    parametrised test above proves each pinned row is present and right; it
    cannot see a row verdryx holds that tokenfuse does not, which prices a
    model here that tokenfuse charges at the fallback rate."""
    book = PriceBook.default()
    assert set(book._prices) == {row[0] for row in _EXPECTED_DEFAULT_ENTRIES}


@pytest.mark.parametrize(
    "model,above,input_p,output_p,cache_read_p,cache_write_p", _EXPECTED_LONG_CONTEXT
)
def test_price_book_default_long_context_matches_tokenfuse_pricebook(
    model: str,
    above: int,
    input_p: float,
    output_p: float,
    cache_read_p: float,
    cache_write_p: float,
) -> None:
    assert PriceBook.default().long_context(model) == LongContext(
        above, ModelPrice(input_p, output_p, cache_read_p, cache_write_p)
    )


def test_price_book_default_holds_exactly_the_pinned_tiers() -> None:
    """No tier beyond the pinned list and none missing from it, for the
    reason the rows have the same check: a tier verdryx holds that tokenfuse
    does not prices a long call here at a rate tokenfuse never charges."""
    book = PriceBook.default()
    assert set(book._long) == {row[0] for row in _EXPECTED_LONG_CONTEXT}


def _tiered() -> PriceBook:
    # A test book written out here, not the default one: base 1 / 5 / 0.10 /
    # 1.25, long 2 / 10 / 0.20 / 2.50 above 100,000 prompt tokens.
    return (
        PriceBook()
        .with_price("m", ModelPrice(1.0, 5.0, 0.10, 1.25))
        .with_long_context("m", 100_000, ModelPrice(2.0, 10.0, 0.20, 2.50))
        .with_fallback(ModelPrice(15.0, 75.0, 1.5, 18.75))
    )


def test_a_prompt_at_the_threshold_is_base_and_one_token_over_is_long() -> None:
    """Mirrors tokenfuse's a_prompt_at_the_threshold_is_base_and_one_token_over_is_long:
    100,000 input tokens is "up to 100,000", the base rate, $0.10; 100,001 is
    over, every part at the long rate, $0.200002."""
    book = _tiered()
    assert book.price("m", input_tokens=100_000, output_tokens=0) == pytest.approx(0.10)
    assert book.price("m", input_tokens=100_001, output_tokens=0) == pytest.approx(0.200002)
    assert book.lookup("m") == ModelPrice(1.0, 5.0, 0.10, 1.25)


def test_cache_reads_and_writes_count_toward_the_prompt() -> None:
    """40,000 input + 40,000 cache read + 20,001 cache write = 100,001, over the
    line though no part is: 0.08 + 0.008 + 0.0500025 = $0.1380025, where the
    base rate would be 0.04 + 0.004 + 0.02500125."""
    book = _tiered()
    cost = book.price(
        "m",
        input_tokens=40_000,
        output_tokens=0,
        cache_read_tokens=40_000,
        cache_write_tokens=20_001,
    )
    assert cost == pytest.approx(0.1380025)


def test_the_long_rate_prices_output_too() -> None:
    """Over the line, output pays the long rate: 100,001 x 2 + 1,000 x 10 per
    Mtok = $0.210002. A long answer does not move a short prompt."""
    book = _tiered()
    assert book.price("m", input_tokens=100_001, output_tokens=1_000) == pytest.approx(0.210002)
    assert book.price("m", input_tokens=10, output_tokens=500_000) == pytest.approx(2.50001)


def test_a_tier_on_a_model_with_no_row_is_ignored() -> None:
    book = PriceBook().with_fallback(ModelPrice(15.0, 75.0, 1.5, 18.75))
    book.with_long_context("ghost", 1, ModelPrice(0.0, 0.0))
    assert book.price("ghost", input_tokens=1_000_000, output_tokens=0) == pytest.approx(15.0)


def test_price_book_default_haiku_5_5_is_priced_by_prompt_length() -> None:
    """tokenfuse's a_haiku_5_5_short_call_is_priced_at_its_base_rate and
    ..._long_call_...: 1000 input / 500 output at 0.10 / 0.50 is $0.00035
    (the 15 / 75 fallback charged $0.0525); 150,000 input / 1000 output is
    over 100,000, so 0.50 / 2.50: $0.0775."""
    book = PriceBook.default()
    assert book.is_known("claude-haiku-5-5")
    assert book.price("claude-haiku-5-5", input_tokens=1000, output_tokens=500) == pytest.approx(
        0.00035
    )
    assert book.price(
        "claude-haiku-5-5", input_tokens=150_000, output_tokens=1000
    ) == pytest.approx(0.0775)


def test_price_book_default_sonnet_5_5_cache_hits_are_five_percent_of_input() -> None:
    """Anthropic's footnote 2: cache hits on Opus 5.5 and Sonnet 5.5 are 0.05x
    input, 0.10 for Sonnet 5.5, where the row held Sonnet 5's 0.20."""
    assert PriceBook.default().lookup("claude-sonnet-5-5").cache_read_per_mtok_usd == 0.10


#: The OpenAI ids tokenfuse prices (its `OPENAI` table), each bare and under
#: OpenRouter's `openai/` name. An `openai/` id is OpenAI's own model sold at
#: OpenAI's list rate (tokenfuse's invariant 107), so the two names must hold
#: the same row and the same long-prompt tier.
_OPENAI_IDS = [
    "gpt-4.1",
    "gpt-4.1-mini",
    "gpt-4.1-nano",
    "gpt-4o",
    "gpt-4o-mini",
    "gpt-5.2-pro",
    "gpt-5.4",
    "gpt-5.4-mini",
    "gpt-5.4-pro",
    "gpt-5.5",
    "gpt-5.5-pro",
    "gpt-5.6-cyber",
    "gpt-5.6-luna",
    "gpt-5.6-sol",
    "gpt-5.6-terra",
    "gpt-6-astra",
    "gpt-6-cyber",
    "gpt-6-luna",
    "gpt-6-sol",
    "gpt-6.1-sol",
    "gpt-6.1-terra",
    "gpt-6.2-astra",
    "gpt-6.2-cyber",
    "gpt-6.2-sol",
    "gpt-6.3-astra",
    "o1",
]


@pytest.mark.parametrize("model", _OPENAI_IDS)
def test_openrouter_openai_id_is_priced_at_the_openai_row(model: str) -> None:
    book = PriceBook.default()
    alias = f"openai/{model}"
    assert book.is_known(model)
    assert book.is_known(alias)
    assert book.lookup(alias) == book.lookup(model)
    assert book.long_context(alias) == book.long_context(model)


#: (id whose endpoint may be regional, the list-rate id of the same model).
#: Tokenfuse prices the first at list plus 10 percent (its `regional()`
#: helper in crates/gateway/src/pricebook.rs); a typo in one hand-written
#: rate shows here as a ratio that is not 1.1.
_REGIONAL_PAIRS = [
    ("anthropic.claude-fable-5-2", "claude-fable-5-2"),
    ("anthropic.claude-fable-5-1", "claude-fable-5-1"),
    ("anthropic.claude-fable-5", "claude-fable-5"),
    ("anthropic.claude-opus-5-5", "claude-opus-5-5"),
    ("anthropic.claude-opus-5", "claude-opus-5"),
    ("anthropic.claude-opus-4-8", "claude-opus-4-8"),
    ("anthropic.claude-opus-4-7", "claude-opus-4-7"),
    ("anthropic.claude-opus-4-6-v1", "claude-opus-4-6"),
    ("us.anthropic.claude-opus-4-6-v1", "claude-opus-4-6"),
    ("eu.anthropic.claude-opus-4-6-v1", "claude-opus-4-6"),
    ("jp.anthropic.claude-opus-4-6-v1", "claude-opus-4-6"),
    ("apac.anthropic.claude-opus-4-6-v1", "claude-opus-4-6"),
    ("claude-opus-4-5@20251101", "claude-opus-4-5"),
    ("anthropic.claude-opus-4-5-20251101-v1:0", "claude-opus-4-5"),
    ("us.anthropic.claude-opus-4-5-20251101-v1:0", "claude-opus-4-5"),
    ("eu.anthropic.claude-opus-4-5-20251101-v1:0", "claude-opus-4-5"),
    ("anthropic.claude-sonnet-5-5", "claude-sonnet-5-5"),
    ("anthropic.claude-sonnet-5", "claude-sonnet-5"),
    ("anthropic.claude-sonnet-4-6", "claude-sonnet-4-6"),
    ("us.anthropic.claude-sonnet-4-6", "claude-sonnet-4-6"),
    ("eu.anthropic.claude-sonnet-4-6", "claude-sonnet-4-6"),
    ("jp.anthropic.claude-sonnet-4-6", "claude-sonnet-4-6"),
    ("claude-sonnet-4-5@20250929", "claude-sonnet-4-5"),
    ("anthropic.claude-sonnet-4-5-20250929-v1:0", "claude-sonnet-4-5"),
    ("us.anthropic.claude-sonnet-4-5-20250929-v1:0", "claude-sonnet-4-5"),
    ("eu.anthropic.claude-sonnet-4-5-20250929-v1:0", "claude-sonnet-4-5"),
    ("jp.anthropic.claude-sonnet-4-5-20250929-v1:0", "claude-sonnet-4-5"),
    ("claude-haiku-4-5@20251001", "claude-haiku-4-5"),
    ("anthropic.claude-haiku-4-5", "claude-haiku-4-5"),
    ("anthropic.claude-haiku-4-5-20251001-v1:0", "claude-haiku-4-5"),
    ("us.anthropic.claude-haiku-4-5-20251001-v1:0", "claude-haiku-4-5"),
    ("eu.anthropic.claude-haiku-4-5-20251001-v1:0", "claude-haiku-4-5"),
]


@pytest.mark.parametrize("regional_id,list_id", _REGIONAL_PAIRS)
def test_price_book_default_regional_id_is_list_plus_ten_percent(
    regional_id: str, list_id: str
) -> None:
    book = PriceBook.default()
    assert book.is_known(regional_id), f"{regional_id} should be an exact entry"
    assert book.is_known(list_id), f"{list_id} should be an exact entry"
    regional = book.lookup(regional_id)
    listed = book.lookup(list_id)
    for got, base in [
        (regional.input_per_mtok_usd, listed.input_per_mtok_usd),
        (regional.output_per_mtok_usd, listed.output_per_mtok_usd),
        (regional.cache_read_per_mtok_usd, listed.cache_read_per_mtok_usd),
        (regional.cache_write_per_mtok_usd, listed.cache_write_per_mtok_usd),
    ]:
        assert got == pytest.approx(base * 1.1)


def test_price_book_default_new_2026_models_resolve_by_exact_match_not_fallback() -> None:
    book = PriceBook.default()
    for model in [
        "claude-haiku-4-5",
        "claude-haiku-4-5-20251001",
        "claude-sonnet-4-5",
        "claude-sonnet-4-5-20250929",
        "claude-opus-4-5",
        "claude-opus-4-5-20251101",
        "gpt-4o",
        "gpt-4o-mini",
        "o1",
    ]:
        assert book.is_known(model), f"{model} should be an exact entry"
    # Still no exact entry for a genuinely unknown model -- it must fall
    # back rather than silently gaining a made-up price.
    assert not book.is_known("some-future-model-nobody-has-priced-yet")
    assert book.lookup("some-future-model-nobody-has-priced-yet") is not None


def test_price_book_default_generic_prefix_entries_are_distinct_from_dated_ones() -> None:
    """The illustrative generic entries ("claude-sonnet", "claude-haiku",
    "gpt") are their own rows, not aliases of the dated exact entries --
    verified by asserting claude-haiku's rate differs from
    claude-haiku-4-5's, matching tokenfuse's own price book."""
    book = PriceBook.default()
    assert book.lookup("claude-haiku") != book.lookup("claude-haiku-4-5")
    assert book.lookup("claude-sonnet") == book.lookup("claude-sonnet-4-5")


def test_price_book_default_haiku_4_5_sample_estimate_is_in_sane_milli_dollar_range() -> None:
    """Mirrors tokenfuse's own haiku_4_5_sample_estimate_is_in_sane_milli_dollar_range
    test: a 1000-input/500-output claude-haiku-4-5 call should land in the
    single-digit-to-low-tens-of-milli-dollars range, guarding against a
    units mistake (get the per-Mtok conversion wrong by 1e6 and this would
    report either sub-micro-dollar or multi-dollar costs instead)."""
    book = PriceBook.default()
    cost = book.price("claude-haiku-4-5", input_tokens=1000, output_tokens=500)
    # input: 1000 * $1.00/1e6 = $0.001; output: 500 * $5.00/1e6 = $0.0025
    # total = $0.0035 = 3.5 milli-dollars.
    assert cost == pytest.approx(0.0035)
    assert 0.0001 < cost < 1.0, f"cost {cost} is outside the sane milli-dollar range"


#: The models OpenAI and Anthropic list above the 15 / 75 fallback.
_DEARER_THAN_THE_FALLBACK = {
    "claude-fable-5-2-fast",
    "claude-mythos-5-2-fast",
    "global.openai.gpt-6-cyber",
    "global.openai.gpt-6.2-cyber",
    "gpt-5.2-pro",
    "gpt-5.4-pro",
    "gpt-5.5-pro",
    "gpt-6-cyber",
    "gpt-6.2-cyber",
    "openai.gpt-5.6-cyber",
    "openai.gpt-6-cyber",
    "openai.gpt-6.2-cyber",
    "openai/gpt-5.2-pro",
    "openai/gpt-5.2-pro:batch",
    "openai/gpt-5.4-pro",
    "openai/gpt-5.4-pro:batch",
    "openai/gpt-5.5-pro",
    "openai/gpt-5.5-pro:batch",
    "openai/gpt-6-cyber",
    "openai/gpt-6.2-cyber",
    "us-gov.openai.gpt-5.6-cyber",
    "us.openai.gpt-5.6-cyber",
    "us.openai.gpt-6-cyber",
    "us.openai.gpt-6.2-cyber",
}


def test_price_book_default_fallback_stays_at_least_as_expensive_as_opus() -> None:
    """Mirrors tokenfuse's opus_4_5_is_the_most_expensive_entry_the_fallback_stays_conservative
    test (ADR-8): the fallback should remain at least as expensive as any
    known model, so an unrecognized model is never under-priced relative to
    what is actually known."""
    book = PriceBook.default()
    opus_cost = book.price("claude-opus-4-5", input_tokens=1_000_000, output_tokens=1_000_000)
    fallback_cost = book.price(
        "truly-unknown-model", input_tokens=1_000_000, output_tokens=1_000_000
    )
    assert fallback_cost >= opus_cost
    # Opus 4.5 stopped being the dearest row: a regional Claude Fable id is
    # 11 / 55. Every row, so a dearer model added later fails here rather
    # than being under-priced by the fallback. Input and output only, which
    # is the claim tokenfuse's own price book makes ("nothing in the book is
    # dearer in input or output"): o1's cached input, 7.50, is above the
    # fallback's cache read, 1.50, in tokenfuse's book and so in this one.
    # The models whose own list is above 15 / 75 are named, as tokenfuse's
    # `the_fallback_is_at_least_every_row_in_every_column` names them, so none
    # joins them unseen and no stale name stays.
    fallback = book.lookup("truly-unknown-model")
    dearer = {
        model
        for model, *_ in _EXPECTED_DEFAULT_ENTRIES
        if book.lookup(model).input_per_mtok_usd > fallback.input_per_mtok_usd
        or book.lookup(model).output_per_mtok_usd > fallback.output_per_mtok_usd
    }
    assert dearer == _DEARER_THAN_THE_FALLBACK


def test_price_book_default_prices_the_measured_vertex_gemini_call_at_list() -> None:
    """The call tokenfuse's invariant 80 measured on 2026-10-07 through Vertex
    AI's OpenAI-compatible endpoint: google/gemini-2.5-flash, 14 input and
    619 output tokens (the reasoning counted as output). At Google's 0.30 /
    2.50 per Mtok that is $0.0015517; tokenfuse settles it at 1552 micro-USD
    after rounding up once. At the 15 / 75 fallback it was $0.046635."""
    book = PriceBook.default()
    assert book.is_known("google/gemini-2.5-flash")
    cost = book.price("google/gemini-2.5-flash", input_tokens=14, output_tokens=619)
    assert cost == pytest.approx(0.0015517)


def test_price_book_default_fallback_never_raises_for_unknown_model() -> None:
    # PriceBook.default() always configures a fallback, so an unknown model
    # resolves to a (conservative) price rather than raising ValueError.
    cost = PriceBook.default().price("anything-goes-here", input_tokens=1, output_tokens=1)
    assert cost > 0.0


# ------------------------------------------------------------------
# Dated prices: tokenfuse's schedules (its invariant 157) and reroutes (156)
# ------------------------------------------------------------------

#: (model, first day, input, output, cache read, cache write) of every dated
#: step in tokenfuse's published price book, the `price_book.schedule` rows
#: whose status is `steps`, as tokenfuse carries it after
#: TAIPANBOX/tokenfuse#578 (2026-12-10) and its 3.6 Flash follow-up
#: (tokenfuse 3a593f1, closes tokenfuse#586), sorted by model.
_EXPECTED_SCHEDULE = [
    ("gemini-3.6-flash", "2027-01-01", 1.50, 7.50, 0.15, 1.50),
    ("gemini-3.8-flash", "2027-01-01", 1.50, 7.50, 0.15, 1.50),
    ("google/gemini-3.6-flash", "2027-01-01", 1.65, 8.25, 0.165, 1.65),
    ("google/gemini-3.7-flash", "2027-01-01", 1.65, 8.25, 0.165, 1.65),
    ("google/gemini-3.8-flash", "2027-01-01", 1.65, 8.25, 0.165, 1.65),
    ("google/gemini-4-hydrogen", "2027-01-12", 1.65, 8.25, 0.0825, 2.0625),
    ("google/gemini-4-neon", "2027-01-12", 3.30, 16.50, 0.165, 4.125),
]

#: (model, date or None for a reroute in effect when read, the model serving
#: it), every `price_book.lifecycle` row whose `after` is `served_by`, at the
#: same commit. A refusal is not here: a refused id is not served, so it has
#: no other price.
_EXPECTED_REROUTES = [
    ("gemini-2.5-flash", "2026-12-01", "gemini-3.5-flash-lite"),
    ("gemini-2.5-pro", "2026-12-01", "gemini-3.8-flash"),
    ("gemini-3.5-flash", None, "gemini-3.6-flash"),
    ("gemini-3.7-flash", None, "gemini-3.8-flash"),
    ("gemini-4-argon", "2026-12-15", "gemini-4-carbon"),
]


def _ms(iso: str) -> int:
    return int(datetime.fromisoformat(iso.replace("Z", "+00:00")).timestamp() * 1000)


def test_price_book_default_schedule_matches_tokenfuse_pricebook() -> None:
    got = [
        (
            model,
            step.starts.isoformat(),
            step.price.input_per_mtok_usd,
            step.price.output_per_mtok_usd,
            step.price.cache_read_per_mtok_usd,
            step.price.cache_write_per_mtok_usd,
        )
        for model, steps in PriceBook.default().schedules()
        for step in steps
    ]
    assert got == _EXPECTED_SCHEDULE


def test_price_book_default_reroutes_match_tokenfuse_pricebook() -> None:
    got = [
        (model, on.isoformat() if on else None, target)
        for model, on, target in PriceBook.default().reroutes()
    ]
    assert got == _EXPECTED_REROUTES


def test_a_call_is_priced_at_its_own_date() -> None:
    """Mirrors tokenfuse's a_scheduled_price_takes_effect_on_its_date: 3.8
    Flash's 1M input tokens cost 0.75 on 2026-12-30 and 1.50 on 2027-01-02.
    The vendor's date names no zone, so from 10:00 UTC on 2026-12-31 (midnight
    at UTC+14) to 12:00 UTC on 2027-01-01 a call pays the dearer side; one
    millisecond before the window it is still 0.75. The undated price is the
    row."""
    book = PriceBook.default()

    def at(ms: int) -> float:
        return book.price_at("gemini-3.8-flash", 1_000_000, 0, at_ms=ms)

    assert at(_ms("2026-12-30T12:00:00Z")) == pytest.approx(0.75)
    assert at(_ms("2026-12-31T10:00:00Z") - 1) == pytest.approx(0.75)
    assert at(_ms("2026-12-31T10:00:00Z")) == pytest.approx(1.50)
    assert at(_ms("2027-01-02T00:00:00Z")) == pytest.approx(1.50)
    assert book.price("gemini-3.8-flash", 1_000_000, 0) == pytest.approx(0.75)


def test_a_rerouted_id_is_priced_as_the_model_serving_it_that_day() -> None:
    """Mirrors tokenfuse's a_rerouted_id_is_priced_as_its_replacement_from_the_step:
    the Gemini API serves gemini-3.7-flash and gemini-2.5-pro with 3.8 Flash and
    bills its price, so both follow it to 1.50 on 2027-01-02; before 2.5 Pro's
    reroute date its own row (0.75) is the price."""
    book = PriceBook.default()
    jan = _ms("2027-01-02T00:00:00Z")
    assert book.price_at("gemini-3.7-flash", 1_000_000, 0, at_ms=jan) == pytest.approx(1.50)
    assert book.price_at("gemini-2.5-pro", 1_000_000, 0, at_ms=jan) == pytest.approx(1.50)
    nov = _ms("2026-11-01T00:00:00Z")
    assert book.price_at("gemini-2.5-pro", 1_000_000, 0, at_ms=nov) == pytest.approx(0.75)


def test_a_reroute_between_rates_pays_the_dearer_side_in_its_window() -> None:
    """A test book, as tokenfuse's chains_cycles_refusals_and_unknown_targets:
    `old` at 1.00 served by `new` at 4.00 from 2027-05-07 costs 1.00 before
    10:00 UTC on 2027-05-06, 4.00 in the window and after it; the other way
    round the window pays the dearer 4.00 and after it the cheaper 1.00. A
    cycle and a target with no row are priced at the id's own row."""

    def book(old: float, new: float) -> PriceBook:
        return (
            PriceBook()
            .with_price("old", ModelPrice(old, 0.0))
            .with_price("new", ModelPrice(new, 0.0))
            .with_reroute("old", date(2027, 5, 7), "new")
            .with_fallback(ModelPrice(15.0, 75.0, 1.5, 18.75))
        )

    before = _ms("2027-05-06T10:00:00Z") - 1
    window = _ms("2027-05-06T10:00:00Z")
    after = _ms("2027-05-08T00:00:00Z")
    up = book(1.0, 4.0)
    got_up = [up.price_at("old", 1_000_000, 0, at_ms=t) for t in (before, window, after)]
    assert got_up == pytest.approx([1.0, 4.0, 4.0])
    down = book(4.0, 1.0)
    got_down = [down.price_at("old", 1_000_000, 0, at_ms=t) for t in (before, window, after)]
    assert got_down == pytest.approx([4.0, 4.0, 1.0])
    cycle = (
        PriceBook()
        .with_price("a", ModelPrice(2.0, 0.0))
        .with_price("b", ModelPrice(3.0, 0.0))
        .with_reroute("a", None, "b")
        .with_reroute("b", None, "a")
    )
    assert cycle.price_at("a", 1_000_000, 0, at_ms=after) == pytest.approx(3.0)
    lost = PriceBook().with_price("a", ModelPrice(2.0, 0.0)).with_reroute("a", None, "gone")
    assert lost.price_at("a", 1_000_000, 0, at_ms=after) == pytest.approx(2.0)


def _chain(n: int) -> PriceBook:
    """``n`` ids, each served by the next and all in effect, priced n, n-1,
    ..., 1: the shape of tokenfuse's ``MAX_SERVED_BY_DEPTH`` boundary."""
    names = [f"m{i}" for i in range(n)]
    book = PriceBook()
    for i, name in enumerate(names):
        book.with_price(name, ModelPrice(float(n - i), 0.0))
    for i in range(n - 1):
        book.with_reroute(names[i], None, names[i + 1])
    return book


def test_a_chain_past_tokenfuses_depth_is_priced_at_the_dearest_row() -> None:
    """tokenfuse follows a reroute chain through four hops
    (``MAX_SERVED_BY_DEPTH = 4``): five ids end at the last, priced 1; six
    stop at the fifth and are priced at the dearest row visited, 6."""
    at = _ms("2027-01-02T00:00:00Z")
    assert _chain(5).price_at("m0", 1_000_000, 0, at_ms=at) == pytest.approx(1.0)
    assert _chain(6).price_at("m0", 1_000_000, 0, at_ms=at) == pytest.approx(6.0)


def test_an_operators_row_is_the_price_on_every_date() -> None:
    """As tokenfuse's ``PriceBook::insert``: a row set again drops the id's
    schedule, its long-prompt tier and its reroute, so 3.8 Flash set to 5.00
    costs 5.00 in 2027 too, and gemini-2.5-pro set to 5.00 is no longer
    priced as 3.8 Flash."""
    jan = _ms("2027-01-02T00:00:00Z")
    flash = PriceBook.default().with_price("gemini-3.8-flash", ModelPrice(5.0, 5.0))
    assert flash.price_at("gemini-3.8-flash", 1_000_000, 0, at_ms=jan) == pytest.approx(5.0)
    assert "gemini-3.8-flash" not in dict(flash.schedules())
    pro = PriceBook.default().with_price("gemini-2.5-pro", ModelPrice(5.0, 5.0))
    assert pro.price_at("gemini-2.5-pro", 1_000_000, 0, at_ms=jan) == pytest.approx(5.0)
    assert pro.price("gemini-2.5-pro", 300_000, 0) == pytest.approx(1.5)


def test_a_schedule_tokenfuse_refuses_is_refused() -> None:
    """As tokenfuse's ``insert_schedule``: no steps, two steps on one day and,
    on a row with a long-prompt tier, a step with none are refused; so is a
    tier for a row whose steps name none (``insert_long_context``)."""
    step = PriceStep(date(2027, 1, 1), ModelPrice(2.0, 0.0))
    with pytest.raises(ValueError):
        PriceBook().with_price("a", ModelPrice(1.0, 0.0)).with_schedule("a", [])
    with pytest.raises(ValueError):
        PriceBook().with_price("a", ModelPrice(1.0, 0.0)).with_schedule("a", [step, step])
    tiered = PriceBook().with_price("a", ModelPrice(1.0, 0.0))
    tiered.with_long_context("a", 100, ModelPrice(3.0, 0.0))
    with pytest.raises(ValueError):
        tiered.with_schedule("a", [step])
    stepped = PriceBook().with_price("a", ModelPrice(1.0, 0.0)).with_schedule("a", [step])
    with pytest.raises(ValueError):
        stepped.with_long_context("a", 100, ModelPrice(3.0, 0.0))


#: The same inputs tokenfuse's tests price, and what tokenfuse charges:
#: (model, instant, milliseconds before it, USD for 1M input tokens). From
#: its ``a_scheduled_price_takes_effect_on_its_date``,
#: ``vertex_3_8_and_3_7_flash_carry_their_introductory_and_standard_prices``
#: and ``a_rerouted_id_is_priced_as_its_replacement_from_the_step``.
_TOKENFUSE_CHARGES = [
    ("gemini-3.8-flash", "2026-12-30T12:00:00Z", 0, 0.75),
    ("gemini-3.8-flash", "2026-12-31T10:00:00Z", 0, 1.50),
    ("gemini-3.8-flash", "2027-01-02T00:00:00Z", 0, 1.50),
    ("google/gemini-3.8-flash", "2026-12-31T10:00:00Z", 1, 0.825),
    ("google/gemini-3.8-flash", "2026-12-31T10:00:00Z", 0, 1.65),
    ("google/gemini-3.8-flash", "2027-01-01T12:00:00Z", 1, 1.65),
    ("google/gemini-3.8-flash", "2027-01-01T12:00:00Z", 0, 1.65),
    ("google/gemini-3.7-flash", "2026-12-31T10:00:00Z", 1, 0.825),
    ("google/gemini-3.7-flash", "2027-01-01T12:00:00Z", 0, 1.65),
    ("google/gemini-3.6-flash", "2026-12-31T10:00:00Z", 1, 0.825),
    ("google/gemini-3.6-flash", "2027-01-02T00:00:00Z", 0, 1.65),
    ("gemini-3.7-flash", "2027-01-02T00:00:00Z", 0, 1.50),
    ("gemini-2.5-pro", "2027-01-02T00:00:00Z", 0, 1.50),
    ("gemini-2.5-pro", "2026-11-01T00:00:00Z", 0, 0.75),
]


@pytest.mark.parametrize(("model", "at", "minus_ms", "usd"), _TOKENFUSE_CHARGES)
def test_price_at_charges_what_tokenfuse_charges(
    model: str, at: str, minus_ms: int, usd: float
) -> None:
    got = PriceBook.default().price_at(model, 1_000_000, 0, at_ms=_ms(at) - minus_ms)
    assert got == pytest.approx(usd)
