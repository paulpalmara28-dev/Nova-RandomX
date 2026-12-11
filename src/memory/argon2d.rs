// DEEPHASH — Primitivas Argon2d / BlaMka

#[inline(always)]
fn blamka(a: u64, b: u64) -> u64 {
    let low_a = a & 0xffff_ffff;
    let low_b = b & 0xffff_ffff;

    a.wrapping_add(b)
        .wrapping_add(low_a.wrapping_mul(low_b).wrapping_mul(2))
}

#[inline(always)]
fn g(v: &mut [u64; 16], a: usize, b: usize, c: usize, d: usize) {
    v[a] = blamka(v[a], v[b]);
    v[d] = (v[d] ^ v[a]).rotate_right(32);

    v[c] = blamka(v[c], v[d]);
    v[b] = (v[b] ^ v[c]).rotate_right(24);

    v[a] = blamka(v[a], v[b]);
    v[d] = (v[d] ^ v[a]).rotate_right(16);

    v[c] = blamka(v[c], v[d]);
    v[b] = (v[b] ^ v[c]).rotate_right(63);
}

#[inline(always)]
fn blamka_round(v: &mut [u64; 16]) {
    g(v, 0, 4, 8, 12);
    g(v, 1, 5, 9, 13);
    g(v, 2, 6, 10, 14);
    g(v, 3, 7, 11, 15);

    g(v, 0, 5, 10, 15);
    g(v, 1, 6, 11, 12);
    g(v, 2, 7, 8, 13);
    g(v, 3, 4, 9, 14);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn blamka_zero() {
        assert_eq!(blamka(0, 0), 0);
    }

    #[test]
    fn blamka_small_values() {
        assert_eq!(blamka(1, 2), 7);
        assert_eq!(blamka(3, 4), 31);
    }

    #[test]
    fn blamka_wraps_correctly() {
        assert_eq!(blamka(u64::MAX, 1), 0x1_ffff_fffe);
    }

    #[test]
    fn round_is_deterministic() {
        let mut a = [0u64; 16];
        let mut b = [0u64; 16];

        for i in 0..16 {
            a[i] = i as u64;
            b[i] = i as u64;
        }

        blamka_round(&mut a);
        blamka_round(&mut b);

        assert_eq!(a, b);
        assert_ne!(a, [0u64; 16]);
    }
}

// Cada bloque Argon2d contiene 128 palabras de 64 bits (1024 bytes).
pub type Argon2Block = [u64; 128];

pub fn fill_block(
    previous: &Argon2Block,
    reference: &Argon2Block,
    current: &mut Argon2Block,
    with_xor: bool,
) {
    let mut r = [0u64; 128];
    let mut tmp = [0u64; 128];

    for i in 0..128 {
        r[i] = previous[i] ^ reference[i];
        tmp[i] = r[i];

        if with_xor {
            tmp[i] ^= current[i];
        }
    }

    // Primera etapa: ocho grupos consecutivos de 16 palabras.
    for group in 0..8 {
        let start = group * 16;
        let mut words = [0u64; 16];

        words.copy_from_slice(&r[start..start + 16]);
        blamka_round(&mut words);
        r[start..start + 16].copy_from_slice(&words);
    }

    // Segunda etapa: ocho grupos de palabras intercaladas.
    for group in 0..8 {
        let mut words = [0u64; 16];

        for pair in 0..8 {
            let offset = pair * 16 + group * 2;
            words[pair * 2] = r[offset];
            words[pair * 2 + 1] = r[offset + 1];
        }

        blamka_round(&mut words);

        for pair in 0..8 {
            let offset = pair * 16 + group * 2;
            r[offset] = words[pair * 2];
            r[offset + 1] = words[pair * 2 + 1];
        }
    }

    for i in 0..128 {
        current[i] = tmp[i] ^ r[i];
    }
}

#[cfg(test)]
mod fill_block_tests {
    use super::*;

    #[test]
    fn zero_blocks_produce_zero() {
        let zero = [0u64; 128];
        let mut output = [0u64; 128];

        fill_block(&zero, &zero, &mut output, false);

        assert_eq!(output, zero);
    }

    #[test]
    fn deterministic_blocks() {
        let mut previous = [0u64; 128];
        let mut reference = [0u64; 128];

        for i in 0..128 {
            previous[i] = i as u64;
            reference[i] = (i as u64).wrapping_mul(17);
        }

        let mut a = [0u64; 128];
        let mut b = [0u64; 128];

        fill_block(&previous, &reference, &mut a, false);
        fill_block(&previous, &reference, &mut b, false);

        assert_eq!(a, b);
        assert_ne!(a, [0u64; 128]);
    }

    #[test]
    fn xor_mode_includes_existing_block() {
        let previous = [0x12345678u64; 128];
        let reference = [0xabcdef12u64; 128];
        let original = [0xdeadbeefu64; 128];

        let mut without_xor = original;
        let mut with_xor = original;

        fill_block(&previous, &reference, &mut without_xor, false);
        fill_block(&previous, &reference, &mut with_xor, true);

        for i in 0..128 {
            assert_eq!(with_xor[i], without_xor[i] ^ original[i]);
        }
    }
}

#[cfg(test)]
mod official_fill_block_tests {
    use super::*;

    #[test]
    fn matches_randomx_official_fill_block() {
        let vectors = include_str!("../../tests/vectors/randomx_argon2_fill_block.hex");

        let expected: Vec<u64> = vectors
            .lines()
            .map(|line| u64::from_str_radix(line, 16).unwrap())
            .collect();

        assert_eq!(expected.len(), 256);

        let mut previous = [0u64; 128];
        let mut reference = [0u64; 128];

        for i in 0..128 {
            previous[i] = i as u64;
            reference[i] = (i as u64) * 17;
        }

        for mode in 0..2 {
            let mut current = if mode == 0 {
                [0u64; 128]
            } else {
                [0xdeadbeefu64; 128]
            };

            fill_block(&previous, &reference, &mut current, mode == 1);

            for i in 0..128 {
                assert_eq!(
                    current[i],
                    expected[mode * 128 + i],
                    "Diferencia en modo {mode}, palabra {i}"
                );
            }
        }
    }
}

// DEEPHASH — Direccionamiento de memoria Argon2d

#[derive(Clone, Copy, Debug)]
pub struct Argon2Position {
    pub pass: u32,
    pub lane: u32,
    pub slice: u32,
    pub index: u32,
}

pub fn index_alpha(
    segment_length: u32,
    lane_length: u32,
    position: Argon2Position,
    pseudo_rand: u32,
    same_lane: bool,
) -> u32 {
    let reference_area_size: u32;

    if position.pass == 0 {
        if position.slice == 0 {
            reference_area_size = position.index.wrapping_sub(1);
        } else if same_lane {
            reference_area_size = position
                .slice
                .wrapping_mul(segment_length)
                .wrapping_add(position.index)
                .wrapping_sub(1);
        } else {
            reference_area_size = position
                .slice
                .wrapping_mul(segment_length)
                .wrapping_sub(if position.index == 0 { 1 } else { 0 });
        }
    } else if same_lane {
        reference_area_size = lane_length
            .wrapping_sub(segment_length)
            .wrapping_add(position.index)
            .wrapping_sub(1);
    } else {
        reference_area_size = lane_length
            .wrapping_sub(segment_length)
            .wrapping_sub(if position.index == 0 { 1 } else { 0 });
    }

    let mut relative_position = pseudo_rand as u64;

    relative_position = relative_position.wrapping_mul(relative_position) >> 32;

    relative_position = (reference_area_size as u64)
        .wrapping_sub(1)
        .wrapping_sub(((reference_area_size as u64).wrapping_mul(relative_position)) >> 32);

    let start_position = if position.pass == 0 {
        0
    } else if position.slice == 3 {
        0
    } else {
        (position.slice + 1).wrapping_mul(segment_length)
    };

    (start_position as u64)
        .wrapping_add(relative_position)
        .wrapping_rem(lane_length as u64) as u32
}

#[cfg(test)]
mod index_alpha_tests {
    use super::*;

    #[test]
    fn index_is_inside_lane() {
        let segment_length = 65536;
        let lane_length = 262144;

        for pass in 0..3 {
            for slice in 0..4 {
                for index in [2, 10, 100, 1000] {
                    let position = Argon2Position {
                        pass,
                        lane: 0,
                        slice,
                        index,
                    };

                    let result =
                        index_alpha(segment_length, lane_length, position, 0x12345678, true);

                    assert!(result < lane_length);
                }
            }
        }
    }
}

#[cfg(test)]
mod official_index_alpha_tests {
    use super::*;

    #[test]
    fn matches_randomx_official_index_alpha() {
        let vectors = include_str!("../../tests/vectors/randomx_index_alpha.txt");

        let mut count = 0;

        for line in vectors.lines() {
            let values: Vec<u32> = line
                .split_whitespace()
                .map(|v| v.parse::<u32>().unwrap())
                .collect();

            assert_eq!(values.len(), 6);

            let position = Argon2Position {
                pass: values[0],
                lane: 0,
                slice: values[1],
                index: values[2],
            };

            let actual = index_alpha(65536, 262144, position, values[4], values[3] != 0);

            assert_eq!(actual, values[5], "Diferencia en vector {count}: {line}");

            count += 1;
        }

        assert_eq!(count, 1320);
    }
}

// RandomX utiliza Argon2d con una sola lane.
pub fn fill_segment(memory: &mut [Argon2Block], pass: u32, slice: u32) {
    assert!(slice < 4, "Slice inválido");
    assert!(memory.len() >= 8);
    assert_eq!(memory.len() % 4, 0);
    assert!(memory.len() <= u32::MAX as usize);

    let lane_length = memory.len() as u32;
    let segment_length = lane_length / 4;

    let starting_index = if pass == 0 && slice == 0 { 2 } else { 0 };

    for i in starting_index..segment_length {
        let curr_offset = (slice * segment_length + i) as usize;

        let prev_offset = if curr_offset == 0 {
            memory.len() - 1
        } else {
            curr_offset - 1
        };

        let pseudo_rand = memory[prev_offset][0];

        let position = Argon2Position {
            pass,
            lane: 0,
            slice,
            index: i,
        };

        let ref_index = index_alpha(
            segment_length,
            lane_length,
            position,
            pseudo_rand as u32,
            true,
        ) as usize;

        // Copias temporales para evitar aliasing mutable.
        let previous = memory[prev_offset];
        let reference = memory[ref_index];

        fill_block(&previous, &reference, &mut memory[curr_offset], pass > 0);
    }
}

#[cfg(test)]
mod official_segment_tests {
    use super::*;

    fn initial_memory() -> Vec<Argon2Block> {
        let mut memory = vec![[0u64; 128]; 32];

        for (b, block) in memory.iter_mut().enumerate() {
            for (i, word) in block.iter_mut().enumerate() {
                *word = ((b as u64) << 32) ^ (i as u64).wrapping_mul(0x9e3779b97f4a7c15);
            }
        }

        memory
    }

    fn block_hex(block: &Argon2Block) -> String {
        let mut result = String::with_capacity(2048);

        for word in block {
            for byte in word.to_le_bytes() {
                result.push_str(&format!("{byte:02x}"));
            }
        }

        result
    }

    #[test]
    fn matches_randomx_official_segments() {
        let vectors = include_str!("../../tests/vectors/randomx_fill_segment.txt");

        let lines: Vec<&str> = vectors.lines().collect();
        assert_eq!(lines.len(), 16);

        for (case, (pass, slice)) in [(0u32, 0u32), (1u32, 1u32)].into_iter().enumerate() {
            let mut memory = initial_memory();

            fill_segment(&mut memory, pass, slice);

            for i in 0..8 {
                let offset = (slice as usize) * 8 + i;
                let expected = lines[case * 8 + i];

                assert_eq!(
                    block_hex(&memory[offset]),
                    expected,
                    "Diferencia en caso {case}, bloque {i}"
                );
            }
        }
    }
}
