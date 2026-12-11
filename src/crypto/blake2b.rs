const IV: [u64; 8] = [
    0x6a09e667f3bcc908,
    0xbb67ae8584caa73b,
    0x3c6ef372fe94f82b,
    0xa54ff53a5f1d36f1,
    0x510e527fade682d1,
    0x9b05688c2b3e6c1f,
    0x1f83d9abfb41bd6b,
    0x5be0cd19137e2179,
];

const SIGMA: [[usize; 16]; 12] = [
    [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15],
    [14, 10, 4, 8, 9, 15, 13, 6, 1, 12, 0, 2, 11, 7, 5, 3],
    [11, 8, 12, 0, 5, 2, 15, 13, 10, 14, 3, 6, 7, 1, 9, 4],
    [7, 9, 3, 1, 13, 12, 11, 14, 2, 6, 5, 10, 4, 0, 15, 8],
    [9, 0, 5, 7, 2, 4, 10, 15, 14, 1, 11, 12, 6, 8, 3, 13],
    [2, 12, 6, 10, 0, 11, 8, 3, 4, 13, 7, 5, 15, 14, 1, 9],
    [12, 5, 1, 15, 14, 13, 4, 10, 0, 7, 6, 3, 9, 2, 8, 11],
    [13, 11, 7, 14, 12, 1, 3, 9, 5, 0, 15, 4, 8, 6, 2, 10],
    [6, 15, 14, 9, 11, 3, 0, 8, 12, 2, 13, 7, 1, 4, 10, 5],
    [10, 2, 8, 4, 7, 6, 1, 5, 15, 11, 9, 14, 3, 12, 13, 0],
    [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15],
    [14, 10, 4, 8, 9, 15, 13, 6, 1, 12, 0, 2, 11, 7, 5, 3],
];

#[inline(always)]
fn g(v: &mut [u64; 16], a: usize, b: usize, c: usize, d: usize, x: u64, y: u64) {
    v[a] = v[a].wrapping_add(v[b]).wrapping_add(x);
    v[d] = (v[d] ^ v[a]).rotate_right(32);
    v[c] = v[c].wrapping_add(v[d]);
    v[b] = (v[b] ^ v[c]).rotate_right(24);
    v[a] = v[a].wrapping_add(v[b]).wrapping_add(y);
    v[d] = (v[d] ^ v[a]).rotate_right(16);
    v[c] = v[c].wrapping_add(v[d]);
    v[b] = (v[b] ^ v[c]).rotate_right(63);
}

fn compress(h: &mut [u64; 8], block: &[u8; 128], counter: u128, last: bool) {
    let mut m = [0u64; 16];

    for (i, chunk) in block.chunks_exact(8).enumerate() {
        m[i] = u64::from_le_bytes(chunk.try_into().unwrap());
    }

    let mut v = [0u64; 16];
    v[..8].copy_from_slice(h);
    v[8..].copy_from_slice(&IV);

    v[12] ^= counter as u64;
    v[13] ^= (counter >> 64) as u64;

    if last {
        v[14] = !v[14];
    }

    for s in SIGMA.iter() {
        g(&mut v, 0, 4, 8, 12, m[s[0]], m[s[1]]);
        g(&mut v, 1, 5, 9, 13, m[s[2]], m[s[3]]);
        g(&mut v, 2, 6, 10, 14, m[s[4]], m[s[5]]);
        g(&mut v, 3, 7, 11, 15, m[s[6]], m[s[7]]);

        g(&mut v, 0, 5, 10, 15, m[s[8]], m[s[9]]);
        g(&mut v, 1, 6, 11, 12, m[s[10]], m[s[11]]);
        g(&mut v, 2, 7, 8, 13, m[s[12]], m[s[13]]);
        g(&mut v, 3, 4, 9, 14, m[s[14]], m[s[15]]);
    }

    for i in 0..8 {
        h[i] ^= v[i] ^ v[i + 8];
    }
}

pub fn blake2b(input: &[u8], output_len: usize) -> Vec<u8> {
    assert!((1..=64).contains(&output_len));

    let mut h = IV;
    h[0] ^= 0x0101_0000 ^ output_len as u64;

    let mut counter = 0u128;
    let mut offset = 0usize;

    while input.len() - offset > 128 {
        let mut block = [0u8; 128];
        block.copy_from_slice(&input[offset..offset + 128]);

        counter += 128;
        compress(&mut h, &block, counter, false);
        offset += 128;
    }

    let remaining = &input[offset..];
    let mut last_block = [0u8; 128];
    last_block[..remaining.len()].copy_from_slice(remaining);

    counter += remaining.len() as u128;
    compress(&mut h, &last_block, counter, true);

    let mut output = [0u8; 64];

    for (i, word) in h.iter().enumerate() {
        output[i * 8..(i + 1) * 8].copy_from_slice(&word.to_le_bytes());
    }

    output[..output_len].to_vec()
}

pub fn blake2b_512(input: &[u8]) -> [u8; 64] {
    blake2b(input, 64).try_into().unwrap()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn to_hex(bytes: &[u8]) -> String {
        bytes.iter().map(|b| format!("{b:02x}")).collect()
    }

    #[test]
    fn empty_message() {
        assert_eq!(
            to_hex(&blake2b_512(b"")),
            concat!(
                "786a02f742015903c6c6fd852552d272",
                "912f4740e15847618a86e217f71f5419",
                "d25e1031afee585313896444934eb04b",
                "903a685b1448b755d56f701afe9be2ce"
            )
        );
    }

    #[test]
    fn abc_message() {
        assert_eq!(
            to_hex(&blake2b_512(b"abc")),
            concat!(
                "ba80a53f981c4d0d6a2797b69f12f6e9",
                "4c212f14685ac4b74b12bb6fdbffa2d",
                "17d87c5392aab792dc252d5de4533cc9",
                "518d38aa8dbf1925ab92386edd4009923"
            )
        );
    }

    #[test]
    fn block_boundaries() {
        for size in [127usize, 128, 129, 255, 256, 257, 1024] {
            let input = vec![0x42u8; size];
            let actual = to_hex(&blake2b_512(&input));

            assert_eq!(actual, python_reference(size, 64), "Fallo con {size} bytes");
        }
    }
}

#[cfg(test)]
mod variable_tests {
    use super::*;

    #[test]
    fn variable_output_matches_python() {
        for output_len in [1usize, 16, 32, 48, 64] {
            for size in [0usize, 3, 127, 128, 129, 256] {
                let input = vec![0x42u8; size];
                let actual = blake2b(&input, output_len);

                let actual_hex: String = actual.iter().map(|b| format!("{b:02x}")).collect();

                assert_eq!(
                    actual_hex,
                    python_reference(size, output_len),
                    "Falló tamaño={size}, salida={output_len}"
                );
            }
        }
    }
}

#[cfg(test)]
fn python_reference(size: usize, output_len: usize) -> &'static str {
    let prefix = format!("{size} {output_len} ");
    include_str!("../../tests/vectors/blake2b_python.txt")
        .lines()
        .find_map(|line| line.strip_prefix(&prefix))
        .expect("Falta un vector BLAKE2b")
}
