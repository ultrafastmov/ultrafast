//! Short labels drawn into sheets of frames, in letters of 3 by 5 squares.

/// A letter's rows, from the top, three bits each. Letters are capitals (but
/// for an s after seconds).
fn glyph(c: char) -> Option<[u8; 5]> {
    Some(match c {
        's' => [0, 3, 6, 1, 6],
        c => match c.to_ascii_uppercase() {
            '0' => [7, 5, 5, 5, 7],
            '1' => [2, 6, 2, 2, 7],
            '2' => [7, 1, 7, 4, 7],
            '3' => [7, 1, 7, 1, 7],
            '4' => [5, 5, 7, 1, 1],
            '5' => [7, 4, 7, 1, 7],
            '6' => [7, 4, 7, 5, 7],
            '7' => [7, 1, 2, 2, 2],
            '8' => [7, 5, 7, 5, 7],
            '9' => [7, 5, 7, 1, 7],
            'A' => [2, 5, 7, 5, 5],
            'B' => [6, 5, 6, 5, 6],
            'C' => [3, 4, 4, 4, 3],
            'D' => [6, 5, 5, 5, 6],
            'E' => [7, 4, 6, 4, 7],
            'F' => [7, 4, 6, 4, 4],
            'G' => [3, 4, 5, 5, 3],
            'H' => [5, 5, 7, 5, 5],
            'I' => [7, 2, 2, 2, 7],
            'J' => [1, 1, 1, 5, 2],
            'K' => [5, 5, 6, 5, 5],
            'L' => [4, 4, 4, 4, 7],
            'M' => [5, 7, 7, 5, 5],
            'N' => [6, 5, 5, 5, 5],
            'O' => [2, 5, 5, 5, 2],
            'P' => [6, 5, 6, 4, 4],
            'Q' => [2, 5, 5, 6, 3],
            'R' => [6, 5, 6, 5, 5],
            'S' => [3, 4, 2, 1, 6],
            'T' => [7, 2, 2, 2, 2],
            'U' => [5, 5, 5, 5, 7],
            'V' => [5, 5, 5, 5, 2],
            'W' => [5, 5, 7, 7, 5],
            'X' => [5, 5, 2, 5, 5],
            'Y' => [5, 5, 2, 2, 2],
            'Z' => [7, 1, 2, 4, 7],
            '.' => [0, 0, 0, 0, 2],
            ',' => [0, 0, 0, 2, 4],
            ':' => [0, 2, 0, 2, 0],
            '-' => [0, 0, 7, 0, 0],
            '+' => [0, 2, 7, 2, 0],
            '_' => [0, 0, 0, 0, 7],
            '/' => [1, 1, 2, 4, 4],
            '#' => [5, 7, 5, 7, 5],
            '(' => [1, 2, 2, 2, 1],
            ')' => [4, 2, 2, 2, 4],
            _ => return None,
        },
    })
}

/// How large a square of a letter is, in px.
const K: usize = 3;

/// The size of `text` as it is drawn.
pub fn size(text: &str) -> (usize, usize) {
    (text.chars().count() * 4 * K + 2 * K, 5 * K + 2 * K)
}

/// Draws `text` on a dark box with its top left corner at `x`, `y` into an
/// image `w` px wide with `channels` bytes a px, as far as it fits.
pub fn draw(img: &mut [u8], w: usize, channels: usize, x: usize, y: usize, text: &str) {
    let h = img.len() / channels / w.max(1);
    let (bw, bh) = size(text);
    let mut put = |px: usize, py: usize, c: [u8; 3]| {
        if px < w && py < h {
            let d = (py * w + px) * channels;
            img[d..d + 3].copy_from_slice(&c);
        }
    };
    for yy in 0..bh {
        for xx in 0..bw {
            put(x + xx, y + yy, [10, 10, 10]);
        }
    }
    for (i, c) in text.chars().enumerate() {
        for (row, bits) in glyph(c).unwrap_or_default().iter().enumerate() {
            for column in (0..3).filter(|column| bits & (4 >> column) != 0) {
                for yy in 0..K {
                    for xx in 0..K {
                        let (px, py) = (K + (i * 4 + column) * K + xx, K + row * K + yy);
                        put(x + px, y + py, [255, 230, 90]);
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn labels_stay_inside_the_image() {
        let mut img = vec![200u8; 40 * 30 * 3];
        draw(&mut img, 40, 3, 4, 4, "B16 +1.20s");
        // The box is dark, its letters are not, and what is past it is as it
        // was.
        assert_eq!(img[(5 * 40 + 5) * 3], 10);
        assert!(img.chunks(3).any(|p| p == [255, 230, 90]));
        let (_, h) = size("B16");
        assert_eq!(img[((4 + h) * 40 + 10) * 3], 200);
        assert_eq!(img[0], 200);
        // Unknown letters are left blank.
        draw(&mut img, 40, 3, 0, 0, "é");
    }
}
