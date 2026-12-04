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

/// Where the number at the start of `s` ends (0: there is none).
pub(crate) fn number_end(s: &str) -> usize {
    let b = s.as_bytes();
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
}
