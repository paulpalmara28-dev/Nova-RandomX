pub const SCRATCHPAD_L1_SIZE: usize = 16_384;
pub const SCRATCHPAD_L2_SIZE: usize = 262_144;
pub const SCRATCHPAD_L3_SIZE: usize = 2_097_152;

pub const SCRATCHPAD_L1_MASK: usize = SCRATCHPAD_L1_SIZE - 8;
pub const SCRATCHPAD_L2_MASK: usize = SCRATCHPAD_L2_SIZE - 8;
pub const SCRATCHPAD_L3_MASK: usize = SCRATCHPAD_L3_SIZE - 8;

pub struct Scratchpad {
    data: Vec<u8>,
}

impl Scratchpad {
    pub fn as_bytes_mut(&mut self) -> &mut [u8] {
        &mut self.data
    }

    pub fn as_bytes(&self) -> &[u8] {
        &self.data
    }

    pub fn new() -> Self {
        Self {
            data: vec![0; SCRATCHPAD_L3_SIZE],
        }
    }

    pub fn address(source: u64, immediate: u32, modifier: u8, same_register: bool) -> usize {
        let mask = if same_register {
            SCRATCHPAD_L3_MASK
        } else if modifier & 3 != 0 {
            SCRATCHPAD_L1_MASK
        } else {
            SCRATCHPAD_L2_MASK
        };

        let base = if same_register { 0 } else { source };
        let displacement = (immediate as i32 as i64) as u64;

        base.wrapping_add(displacement) as usize & mask
    }

    pub fn read_u64(&self, address: usize) -> u64 {
        let bytes: [u8; 8] = self.data[address..address + 8]
            .try_into()
            .expect("Lectura fuera del scratchpad");

        u64::from_le_bytes(bytes)
    }

    pub fn write_u64(&mut self, address: usize, value: u64) {
        self.data[address..address + 8].copy_from_slice(&value.to_le_bytes());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scratchpad_has_correct_size() {
        let scratchpad = Scratchpad::new();
        assert_eq!(scratchpad.data.len(), SCRATCHPAD_L3_SIZE);
    }

    #[test]
    fn addresses_are_aligned() {
        for modifier in 0..4 {
            let address = Scratchpad::address(0x123456789abcdef0, 0xffffffff, modifier, false);

            assert_eq!(address % 8, 0);
        }
    }

    #[test]
    fn same_register_uses_l3() {
        let address = Scratchpad::address(0xffffffffffffffff, 0x12345678, 0, true);

        assert_eq!(address, 0x12345678usize & SCRATCHPAD_L3_MASK);
    }

    #[test]
    fn read_write_roundtrip() {
        let mut scratchpad = Scratchpad::new();

        scratchpad.write_u64(128, 0x123456789abcdef0);

        assert_eq!(scratchpad.read_u64(128), 0x123456789abcdef0);
    }
}
