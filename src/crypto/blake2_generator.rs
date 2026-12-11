use super::blake2b::blake2b;

pub struct Blake2Generator {
    data: [u8; 64],
    index: usize,
}

impl Blake2Generator {
    pub fn new(seed: &[u8], nonce: u32) -> Self {
        let mut data = [0u8; 64];

        let seed_len = seed.len().min(60);
        data[..seed_len].copy_from_slice(&seed[..seed_len]);
        data[60..64].copy_from_slice(&nonce.to_le_bytes());

        Self { data, index: 64 }
    }

    fn check_data(&mut self, needed: usize) {
        if self.index + needed > 64 {
            let hash = blake2b(&self.data, 64);
            self.data.copy_from_slice(&hash);
            self.index = 0;
        }
    }

    pub fn get_byte(&mut self) -> u8 {
        self.check_data(1);

        let result = self.data[self.index];
        self.index += 1;
        result
    }

    pub fn get_u32(&mut self) -> u32 {
        self.check_data(4);

        let result = u32::from_le_bytes(
            self.data[self.index..self.index + 4]
                .try_into()
                .expect("Se requieren cuatro bytes"),
        );

        self.index += 4;
        result
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn deterministic_sequence() {
        let mut a = Blake2Generator::new(b"DEEPHASH", 0);
        let mut b = Blake2Generator::new(b"DEEPHASH", 0);

        for _ in 0..200 {
            assert_eq!(a.get_byte(), b.get_byte());
        }
    }

    #[test]
    fn nonce_changes_sequence() {
        let mut a = Blake2Generator::new(b"DEEPHASH", 0);
        let mut b = Blake2Generator::new(b"DEEPHASH", 1);

        assert_ne!(a.get_u32(), b.get_u32());
    }

    #[test]
    fn seed_is_truncated_to_60_bytes() {
        let seed_a = [0x42u8; 60];
        let seed_b = [0x42u8; 100];

        let mut a = Blake2Generator::new(&seed_a, 7);
        let mut b = Blake2Generator::new(&seed_b, 7);

        for _ in 0..100 {
            assert_eq!(a.get_u32(), b.get_u32());
        }
    }

    #[test]
    fn mixed_reads_are_deterministic() {
        let mut a = Blake2Generator::new(b"RandomX", 123);
        let mut b = Blake2Generator::new(b"RandomX", 123);

        for _ in 0..40 {
            assert_eq!(a.get_byte(), b.get_byte());
            assert_eq!(a.get_u32(), b.get_u32());
        }
    }

    #[test]
    fn crossing_boundary_discards_remaining_bytes() {
        let seed = b"DEEPHASH";
        let mut initial = [0u8; 64];
        initial[..seed.len()].copy_from_slice(seed);

        let first = blake2b(&initial, 64);
        let second = blake2b(&first, 64);

        let mut generator = Blake2Generator::new(seed, 0);

        for _ in 0..62 {
            generator.get_byte();
        }

        // Quedan dos bytes; una lectura u32 fuerza otro bloque.
        let result = generator.get_u32();

        assert_eq!(result, u32::from_le_bytes(second[..4].try_into().unwrap()));
    }
}

#[cfg(test)]
mod official_reference_tests {
    use super::*;

    #[test]
    fn matches_randomx_official_generator() {
        let vectors = include_str!("../../tests/vectors/randomx_blake2_generator.hex");

        let mut generator = Blake2Generator::new(b"DEEPHASH", 123);
        let mut count = 0;

        for (i, expected) in vectors.lines().enumerate() {
            let actual = if i % 2 == 0 {
                format!("{:02x}", generator.get_byte())
            } else {
                format!("{:08x}", generator.get_u32())
            };

            assert_eq!(actual, expected, "Diferencia con RandomX en lectura {i}");

            count += 1;
        }

        assert_eq!(count, 200);
    }
}
