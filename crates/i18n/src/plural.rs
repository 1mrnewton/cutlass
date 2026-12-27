//! Numbers made ready for Fluent.
//!
//! `intl_pluralrules` 7.0.2, which Fluent chooses plurals with, loses the
//! remainder in the CLDR rules that ask for a *range* of one: it reads
//! `n % 100 = 3..10` as `n = 3..10`. So Arabic is right up to 102 and wrong
//! from 103 on, and it also takes 3.5 for a 3. The languages with such rules
//! are Arabic, Belarusian, Breton, Latvian, Lithuanian, Maltese, Prussian and
//! Romanian. Every language the app has, and these but Latvian fractions, was
//! compared with ICU for 0 to 2,999 and for halves to 999.5 (Dec 2026).
//!
//! Here such a number is replaced by a smaller one that the rules read
//! rightly and that takes the same plural, and carries the digits to show
//! beside it.
//!
//! Fluent also writes every fraction with a point. One in a language that
//! writes a comma carries its digits in the same way.

use fluent_bundle::FluentValue;
use fluent_bundle::types::{FluentNumber, FluentNumberOptions};

/// The most decimals [`decimal`] shows: past these an `f64` has none.
const MAX_PLACES: usize = 17;

/// `number` rounded to `places` decimals, all of them shown.
pub(crate) fn decimal(number: f64, places: usize) -> FluentValue<'static> {
    let places = places.min(MAX_PLACES);
    match format!("{number:.places$}").parse::<FluentNumber>() {
        Ok(mut rounded) => {
            // No minus before a zero.
            rounded.value += 0.0;
            FluentValue::Number(rounded)
        }
        Err(_) => FluentValue::from(number),
    }
}

/// `value` as Fluent can take it in `language`, whose fractions start with
/// `point`.
pub(crate) fn countable<'v>(
    language: &str,
    point: char,
    value: &FluentValue<'v>,
) -> FluentValue<'v> {
    let FluentValue::Number(number) = value else {
        return value.clone();
    };
    if !number.value.is_finite() {
        // Choosing a plural for it would panic inside Fluent.
        return FluentValue::String(number.value.to_string().into());
    }
    let mut shown = number.as_string().into_owned();
    let another_point = point != '.' && shown.contains('.');
    if another_point {
        shown = shown.replace('.', point.encode_utf8(&mut [0; 4]));
    }
    // The one field free to hold text. Nothing here formats money, and
    // `NUMBER()` is not offered. It also keeps the stand-in from equalling a
    // variant written as a number.
    let currency = Some(shown);
    match stand_in(language, number.value.abs()) {
        Some(value) => FluentValue::Number(FluentNumber::new(
            value,
            FluentNumberOptions {
                currency,
                ..FluentNumberOptions::default()
            },
        )),
        None if another_point => FluentValue::Number(FluentNumber::new(
            number.value,
            FluentNumberOptions {
                currency,
                ..number.options.clone()
            },
        )),
        None => value.clone(),
    }
}

/// The digits to show for a number that [`countable`] gave some. This is the
/// bundle's formatter; for everything else it leaves the work to Fluent.
pub(crate) fn digits<M>(value: &FluentValue<'_>, _: &M) -> Option<String> {
    match value {
        FluentValue::Number(number) => number.options.currency.clone(),
        _ => None,
    }
}

/// A number with the same plural that the rules read rightly, or `None` when
/// they read this one rightly.
fn stand_in(language: &str, number: f64) -> Option<f64> {
    if number.fract() != 0.0 {
        return match language {
            "ar" | "ars" | "mt" => Some(100.5),
            "be" => Some(102.5),
            "br" => Some(5.5),
            "lt" => Some(0.5),
            _ => None,
        };
    }
    let hundreds = number % 100.0;
    let tens = number % 10.0;
    let within = |low: f64, high: f64| (low..=high).contains(&hundreds);
    let same = match language {
        "ar" | "ars" if hundreds >= 3.0 => hundreds,
        "mt" if number >= 100.0 && within(2.0, 19.0) => hundreds,
        "be" if within(11.0, 14.0) => hundreds,
        "be" if tens >= 2.0 => tens,
        "br" if within(10.0, 19.0) || within(70.0, 79.0) || within(90.0, 99.0) => hundreds,
        "br" if tens == 3.0 || tens == 4.0 => tens,
        "lt" if within(11.0, 19.0) => hundreds,
        "lt" if tens >= 2.0 => tens,
        "lv" | "prg" if within(11.0, 19.0) => hundreds,
        // ICU has 101 with these too, as the CLDR has had it since.
        "ro" if number >= 100.0 && within(1.0, 19.0) => hundreds.max(2.0),
        _ => return None,
    };
    (same != number).then_some(same)
}

#[cfg(test)]
mod tests {
    use super::stand_in;

    #[test]
    fn a_stand_in_is_only_made_where_the_rules_misread() {
        for number in [0.0, 1.0, 2.0, 3.0, 11.0, 99.0, 100.0, 101.0, 102.0, 200.0] {
            assert_eq!(stand_in("ar", number), None, "{number}");
        }
        assert_eq!(stand_in("ar", 103.0), Some(3.0));
        assert_eq!(stand_in("ar", 1_000_011.0), Some(11.0));
        assert_eq!(stand_in("ar", 3.5), Some(100.5));
        for number in [103.0, 111.0, 3.5, 1e300] {
            assert_eq!(stand_in("ru", number), None);
        }
    }
}
