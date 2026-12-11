#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct FpuRegister {
    pub lo: f64,
    pub hi: f64,
}

impl FpuRegister {
    pub fn from_bits(lo: u64, hi: u64) -> Self {
        Self {
            lo: f64::from_bits(lo),
            hi: f64::from_bits(hi),
        }
    }

    pub fn bits(self) -> [u64; 2] {
        [self.lo.to_bits(), self.hi.to_bits()]
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct RegisterFile {
    pub r: [u64; 8],
    pub f: [FpuRegister; 4],
    pub e: [FpuRegister; 4],
    pub a: [FpuRegister; 4],
}

impl RegisterFile {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn clear(&mut self) {
        *self = Self::default();
    }

    pub fn integer(&self, index: usize) -> Option<u64> {
        self.r.get(index).copied()
    }

    pub fn set_integer(&mut self, index: usize, value: u64) -> Result<(), String> {
        let register = self
            .r
            .get_mut(index)
            .ok_or_else(|| format!("Registro R{} invalido", index))?;

        *register = value;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn official_register_sizes() {
        assert_eq!(std::mem::size_of::<FpuRegister>(), 16);
        assert_eq!(std::mem::size_of::<RegisterFile>(), 256);
    }

    #[test]
    fn integer_registers() {
        let mut registers = RegisterFile::new();

        for i in 0..8 {
            registers.set_integer(i, (i as u64) * 100).unwrap();
        }

        for i in 0..8 {
            assert_eq!(registers.integer(i), Some((i as u64) * 100));
        }

        assert!(registers.set_integer(8, 100).is_err());
    }

    #[test]
    fn floating_point_bit_preservation() {
        let values = [
            (0u64, 0u64),
            (0x3ff0000000000000, 0x4000000000000000),
            (0x8000000000000000, 0x7ff0000000000000),
            (0x7ff8000000000001, 0xfff0000000000000),
        ];

        for (lo, hi) in values {
            let register = FpuRegister::from_bits(lo, hi);
            assert_eq!(register.bits(), [lo, hi]);
        }
    }

    #[test]
    fn clear_registers() {
        let mut registers = RegisterFile::new();

        registers.r[3] = 12345;
        registers.f[0] = FpuRegister::from_bits(0x3ff0000000000000, 0x4000000000000000);

        registers.clear();

        assert_eq!(registers.r, [0; 8]);
        assert_eq!(registers.f[0].bits(), [0, 0]);
    }
}
