//! What path data says, before it is read as a path.

/// The largest number in path data, whatever its sign. (A number that is too
/// large to be held is infinite.)
pub fn largest_number(d: &str) -> f64 {
    let (mut most, mut rest) = (0.0f64, d);
    while let Some(c) = rest.chars().next() {
        let end = number_end(rest);
        if end == 0 {
            rest = &rest[c.len_utf8()..];
            continue;
        }
        most = most.max(rest[..end].parse::<f64>().map_or(f64::INFINITY, f64::abs));
        rest = &rest[end..];
    }
    most
}

/// Whether path data holds a number larger than `limit`, whatever its sign:
/// `largest_number(d) > limit`, but a number is only read as one when it has
/// the digits or the exponent to be so large. (Path data is mostly short
/// numbers, and a film reads the same data on every frame: reading each of them
/// cost more than drawing.)
pub fn beyond(d: &str, limit: f64) -> bool {
    if !(limit >= 1.0) {
        return !(largest_number(d) <= limit);
    }
    // A number with at most `short` digits before its point (leading zeros
    // aside) and no exponent is below 10^short, which is no more than `limit`.
    let (mut short, mut ten) = (0usize, 10.0f64);
    while ten <= limit && short < 300 {
        short += 1;
        ten *= 10.0;
    }
    let b = d.as_bytes();
    let mut i = 0;
    while i < b.len() {
        let end = number_len(&b[i..]);
        if end == 0 {
            i += 1;
            continue;
        }
        let n = &b[i..i + end];
        i += end;
        let unsigned = n.strip_prefix(b"-").or_else(|| n.strip_prefix(b"+")).unwrap_or(n);
        let whole = unsigned
            .iter()
            .take_while(|c| c.is_ascii_digit())
            .skip_while(|&&c| c == b'0')
            .count();
        // (One without a digit, a lone point, is no number: read, it is infinite.)
        let digit = n.iter().any(u8::is_ascii_digit);
        if digit && whole <= short && !n.iter().any(|c| matches!(c, b'e' | b'E')) {
            continue;
        }
        // (A number is ASCII, so it is whole text.)
        let v = std::str::from_utf8(n)
            .ok()
            .and_then(|s| s.parse::<f64>().ok())
            .map_or(f64::INFINITY, f64::abs);
        if !(v <= limit) {
            return true;
        }
    }
    false
}

/// Where the number at the start of `s` ends (0: there is none).
pub(crate) fn number_end(s: &str) -> usize {
    number_len(s.as_bytes())
}

/// [`number_end`] of bytes.
fn number_len(b: &[u8]) -> usize {
    let mut i = usize::from(matches!(b.first(), Some(b'+' | b'-')));
    let digits = i;
    let mut dot = false;
    while i < b.len() && (b[i].is_ascii_digit() || (b[i] == b'.' && !dot)) {
        dot |= b[i] == b'.';
        i += 1;
    }
    if i == digits {
        return 0;
    }
    if i < b.len() && matches!(b[i], b'e' | b'E') {
        let sign = usize::from(matches!(b.get(i + 1), Some(b'+' | b'-')));
        let mut j = i + 1 + sign;
        while j < b.len() && b[j].is_ascii_digit() {
            j += 1;
        }
        if j > i + 1 + sign {
            i = j;
        }
    }
    i
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_largest_number_of_a_path_is_found() {
        for (d, most) in [
            ("", 0.0),
            ("M0 0H100V50h-100z", 100.0),
            ("M-10.5 0L4e-2,3z", 10.5),
            ("M1 2c3-40.5.6 7e2-8 9", 700.0),
            ("M0 0a1 1 0 01100 5", 1100.0),
            ("m 1e6,-1e6", 1e6),
            ("M0 0L-1000001 0", 1_000_001.0),
            ("M0 0C1e30 0 5 5 1e2 0Z", 1e30),
            ("M0 0A1e48 1e48 0 1 1 9 9Z", 1e48),
            ("M0 0L1e400 0", f64::INFINITY),
        ] {
            assert_eq!(largest_number(d), most, "{d}");
        }
    }

    /// `beyond` says what `largest_number` would, for any data and limit.
    #[test]
    fn beyond_agrees_with_the_largest_number() {
        let fixed = [
            "",
            "M0 0H100V50h-100z",
            "M0 0L1000000000 0",
            "M0 0L1000000001 0",
            "M0 0L-1000000000.5 0",
            "M0 0L999999999.99999999999 0",
            "M0 0L0000000000001 0",
            "M0 0L00000000000000000000000000.5 0",
            "M0 0L1e9 0L1E+9 0",
            "M0 0L1.000000001e9 0",
            "M0 0L1e-400 1e400",
            "M0 0L.5e10 0",
            "M0 0a1 1 0 011000000000 5",
            "m 1e6,-1e6 l-+-1.2.3e4e5",
            "M0 0L12345678901234567890 0 Ü 9999999999",
            "--1e9999 ++7 .",
        ];
        let mut all: Vec<String> = fixed.iter().map(|s| s.to_string()).collect();
        // and data made at random from the pieces numbers are made of
        let pieces = [
            "0",
            "1",
            "9",
            "5",
            "00",
            ".",
            "-",
            "+",
            "e",
            "E",
            "e-",
            "e+",
            " ",
            ",",
            "M",
            "a",
            "L",
            "Ü",
            "z",
            "123456789",
            "999999999",
            "1000000000",
        ];
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        for _ in 0..20_000 {
            let mut s = String::new();
            for _ in 0..(seed % 13) {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                s.push_str(pieces[(seed % pieces.len() as u64) as usize]);
            }
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            all.push(s);
        }
        for d in &all {
            for limit in [0.5, 1.0, 9.0, 10.0, 1e6, 1e9, 2.5e9, 1e300, f64::INFINITY] {
                assert_eq!(beyond(d, limit), !(largest_number(d) <= limit), "{d:?} beyond {limit}");
            }
        }
    }
}
