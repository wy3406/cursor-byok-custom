//! Per-model token prices, including a higher rate for a long prompt.

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::{Error, Result};

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ModelPriceTier {
    pub above_tokens: u64,
    pub input_per_million: f64,
    pub output_per_million: f64,
    pub cache_read_per_million: f64,
    pub cache_write_per_million: f64,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ModelPrice {
    pub input_per_million: f64,
    pub output_per_million: f64,
    pub cache_read_per_million: f64,
    pub cache_write_per_million: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub above: Option<ModelPriceTier>,
}

impl ModelPrice {
    pub fn flat(
        input_per_million: f64,
        output_per_million: f64,
        cache_read_per_million: f64,
        cache_write_per_million: f64,
    ) -> Self {
        Self {
            input_per_million,
            output_per_million,
            cache_read_per_million,
            cache_write_per_million,
            above: None,
        }
    }

    pub fn rates_for_prompt(&self, prompt_tokens: u64) -> RateSet {
        match &self.above {
            Some(above) if prompt_tokens > above.above_tokens => RateSet::from_tier(above),
            _ => RateSet::from_price(self),
        }
    }
}

pub struct RateSet {
    pub input_per_million: f64,
    pub output_per_million: f64,
    pub cache_read_per_million: f64,
    pub cache_write_per_million: f64,
}

impl RateSet {
    fn from_price(price: &ModelPrice) -> Self {
        Self {
            input_per_million: price.input_per_million,
            output_per_million: price.output_per_million,
            cache_read_per_million: price.cache_read_per_million,
            cache_write_per_million: price.cache_write_per_million,
        }
    }

    fn from_tier(tier: &ModelPriceTier) -> Self {
        Self {
            input_per_million: tier.input_per_million,
            output_per_million: tier.output_per_million,
            cache_read_per_million: tier.cache_read_per_million,
            cache_write_per_million: tier.cache_write_per_million,
        }
    }
}

pub fn validate_price(price: &ModelPrice) -> Result<ModelPrice> {
    let price = price.clone();
    for value in [
        price.input_per_million,
        price.output_per_million,
        price.cache_read_per_million,
        price.cache_write_per_million,
    ] {
        finite_rate(value)?;
    }
    if let Some(above) = &price.above {
        if above.above_tokens == 0 {
            return Err(Error::Config(
                "context price boundary must be greater than zero".into(),
            ));
        }
        for value in [
            above.input_per_million,
            above.output_per_million,
            above.cache_read_per_million,
            above.cache_write_per_million,
        ] {
            finite_rate(value)?;
        }
    }
    Ok(price)
}

fn finite_rate(value: f64) -> Result<()> {
    if value.is_finite() && value >= 0.0 {
        Ok(())
    } else {
        Err(Error::Config(
            "token price must be a non-negative number".into(),
        ))
    }
}

/// Prompt length that selects the price tier: fresh input plus both cache counts.
pub fn prompt_tokens(input: i64, cache_read: i64, cache_write: i64) -> u64 {
    input
        .saturating_add(cache_read)
        .saturating_add(cache_write)
        .max(0) as u64
}

pub fn call_cost_micro(
    price: &ModelPrice,
    input: i64,
    cache_read: i64,
    cache_write: i64,
    output: i64,
) -> i64 {
    let rates = price.rates_for_prompt(prompt_tokens(input, cache_read, cache_write));
    token_micro(input, rates.input_per_million)
        .saturating_add(token_micro(cache_read, rates.cache_read_per_million))
        .saturating_add(token_micro(cache_write, rates.cache_write_per_million))
        .saturating_add(token_micro(output, rates.output_per_million))
}

fn token_micro(tokens: i64, per_million: f64) -> i64 {
    (tokens.max(0) as f64 * per_million).round() as i64
}

pub fn parse_pricing_document(body: &Value) -> Vec<(String, ModelPrice)> {
    let models = body
        .get("data")
        .and_then(|data| data.get("models"))
        .or_else(|| body.get("models"))
        .and_then(Value::as_array);
    models
        .into_iter()
        .flatten()
        .filter_map(|item| {
            let id = item
                .get("modelId")
                .or_else(|| item.get("id"))
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|id| !id.is_empty())?;
            Some((id.to_owned(), parse_catalog_price(item)?))
        })
        .collect()
}

pub fn parse_catalog_price(item: &Value) -> Option<ModelPrice> {
    let scale = currency_scale(item.get("currency").and_then(Value::as_str));
    let input = number(item, &["inputPrice", "input_price", "prompt"])? * scale;
    let output = number(item, &["outputPrice", "output_price", "completion"])? * scale;
    let (cache_read, cache_write) = cache_rates(item.get("cachePricing"), scale);
    let above = long_context(item, input, output, cache_read, cache_write, scale);
    Some(ModelPrice {
        input_per_million: input,
        output_per_million: output,
        cache_read_per_million: cache_read,
        cache_write_per_million: cache_write,
        above,
    })
}

fn currency_scale(currency: Option<&str>) -> f64 {
    match currency
        .unwrap_or("USD")
        .trim()
        .to_ascii_uppercase()
        .as_str()
    {
        "CNY" | "RMB" => 1.0 / 7.0,
        _ => 1.0,
    }
}

fn long_context(
    item: &Value,
    input: f64,
    output: f64,
    cache_read: f64,
    cache_write: f64,
    scale: f64,
) -> Option<ModelPriceTier> {
    if let Some(node) = item.get("longContext").or_else(|| item.get("long_context")) {
        let above_tokens = number(node, &["promptTokensOver", "aboveTokens", "above_tokens"])
            .map(|value| value as u64)
            .filter(|value| *value > 0)?;
        let multiplier = number(node, &["multiplier"]).unwrap_or(1.0);
        let (nested_read, nested_write) = cache_rates(node.get("cachePricing"), scale);
        return Some(ModelPriceTier {
            above_tokens,
            input_per_million: number(node, &["inputPrice", "input_price"])
                .map(|value| value * scale)
                .unwrap_or(input * multiplier),
            output_per_million: number(node, &["outputPrice", "output_price"])
                .map(|value| value * scale)
                .unwrap_or(output * multiplier),
            cache_read_per_million: if node.get("cachePricing").is_some() {
                nested_read
            } else {
                cache_read * multiplier
            },
            cache_write_per_million: if node.get("cachePricing").is_some() {
                nested_write
            } else {
                cache_write * multiplier
            },
        });
    }
    let above_input = number(item, &["inputPriceAbove100k", "input_price_above_100k"])?;
    Some(ModelPriceTier {
        above_tokens: 100_000,
        input_per_million: above_input * scale,
        output_per_million: number(item, &["outputPriceAbove100k", "output_price_above_100k"])
            .map(|value| value * scale)
            .unwrap_or(output),
        cache_read_per_million: number(
            item,
            &["cacheReadPriceAbove100k", "cache_read_price_above_100k"],
        )
        .map(|value| value * scale)
        .unwrap_or(cache_read),
        cache_write_per_million: number(
            item,
            &["cacheWritePriceAbove100k", "cache_write_price_above_100k"],
        )
        .map(|value| value * scale)
        .unwrap_or(cache_write),
    })
}

fn cache_rates(node: Option<&Value>, scale: f64) -> (f64, f64) {
    let Some(node) = node else {
        return (0.0, 0.0);
    };
    if let Some(number) = node
        .as_f64()
        .or_else(|| node.as_i64().map(|value| value as f64))
    {
        return (number * scale, 0.0);
    }
    let read = number(node, &["read", "cacheRead", "cache_read"]).unwrap_or(0.0) * scale;
    let write =
        number(node, &["write5m", "write", "cacheWrite", "cache_write"]).unwrap_or(0.0) * scale;
    (read, write)
}

fn number(value: &Value, keys: &[&str]) -> Option<f64> {
    keys.iter().find_map(|key| {
        value.get(*key).and_then(|item| {
            item.as_f64()
                .or_else(|| item.as_i64().map(|number| number as f64))
                .or_else(|| item.as_str().and_then(|text| text.parse().ok()))
        })
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn catalog_price_keeps_the_higher_rate_for_a_prompt_over_100k() {
        let body = json!({
            "data": {
                "models": [{
                    "modelId": "claude-haiku-5-5",
                    "currency": "USD",
                    "inputPrice": 0.10,
                    "outputPrice": 0.50,
                    "cachePricing": { "read": 0.01, "write5m": 0.125 },
                    "longContext": {
                        "promptTokensOver": 100000,
                        "inputPrice": 0.50,
                        "outputPrice": 2.50,
                        "cachePricing": { "read": 0.05, "write5m": 0.625 }
                    }
                }]
            }
        });
        let parsed = parse_pricing_document(&body);
        assert_eq!(parsed.len(), 1);
        let price = &parsed[0].1;
        assert_eq!(price.input_per_million, 0.10);
        let short = call_cost_micro(price, 100_000, 0, 0, 5_000);
        let long = call_cost_micro(price, 100_001, 0, 0, 5_000);
        assert_eq!(short, 12_500);
        assert!(long > short * 4);
        let over_boundary_with_cache = call_cost_micro(price, 30_000, 80_000, 0, 5_000);
        assert_eq!(over_boundary_with_cache, 31_500);
    }

    #[test]
    fn channel_discount_stays_out_of_the_saved_price() {
        let body = json!({
            "data": {
                "models": [{
                    "modelId": "claude-sonnet-4-6",
                    "currency": "USD",
                    "inputPrice": 3,
                    "outputPrice": 15,
                    "cachePricing": null,
                    "channels": [{ "name": "sale", "discount": 0.6 }]
                }]
            }
        });
        let price = &parse_pricing_document(&body)[0].1;
        assert_eq!(price.input_per_million, 3.0);
        assert_eq!(price.output_per_million, 15.0);
    }

    #[test]
    fn a_prompt_of_exactly_the_boundary_keeps_the_lower_rate() {
        let price = ModelPrice {
            input_per_million: 0.10,
            output_per_million: 0.50,
            cache_read_per_million: 0.01,
            cache_write_per_million: 0.125,
            above: Some(ModelPriceTier {
                above_tokens: 100_000,
                input_per_million: 0.50,
                output_per_million: 2.50,
                cache_read_per_million: 0.05,
                cache_write_per_million: 0.625,
            }),
        };
        assert_eq!(price.rates_for_prompt(100_000).input_per_million, 0.10);
        assert_eq!(price.rates_for_prompt(100_001).input_per_million, 0.50);
    }
}
