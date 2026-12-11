use crate::vm::registers::{FpuRegister, RegisterFile};

const MANTISSA_SIZE: u32 = 52;
const MANTISSA_MASK: u64 = (1u64 << MANTISSA_SIZE) - 1;
const EXPONENT_MASK: u64 = (1u64 << 11) - 1;
const EXPONENT_BIAS: u64 = 1023;

const DYNAMIC_EXPONENT_BITS: u32 = 4;
const STATIC_EXPONENT_BITS: u32 = 4;
const CONST_EXPONENT_BITS: u64 = 0x300;

const DATASET_BASE_SIZE: u64 = 2_147_483_648;
const DATASET_EXTRA_SIZE: u64 = 33_554_368;
const DATASET_ITEM_SIZE: u64 = 64;

const CACHE_LINE_ALIGN_MASK: u64 = (DATASET_BASE_SIZE - 1) & !(DATASET_ITEM_SIZE - 1);

const DATASET_EXTRA_ITEMS: u64 = DATASET_EXTRA_SIZE / DATASET_ITEM_SIZE;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VmConfiguration {
    pub ma: u32,
    pub mx: u32,
    pub read_regs: [usize; 4],
    pub dataset_offset: u64,
    pub e_masks: [u64; 2],
}

pub fn small_positive_float_bits(entropy: u64) -> u64 {
    let mut exponent = entropy >> 59;
    let mantissa = entropy & MANTISSA_MASK;

    exponent += EXPONENT_BIAS;
    exponent &= EXPONENT_MASK;
    exponent <<= MANTISSA_SIZE;

    exponent | mantissa
}

pub fn static_exponent(entropy: u64) -> u64 {
    let mut exponent = CONST_EXPONENT_BITS;

    exponent |= (entropy >> (64 - STATIC_EXPONENT_BITS)) << DYNAMIC_EXPONENT_BITS;

    exponent << MANTISSA_SIZE
}

pub fn float_mask(entropy: u64) -> u64 {
    const MASK_22_BITS: u64 = (1u64 << 22) - 1;

    (entropy & MASK_22_BITS) | static_exponent(entropy)
}

pub fn initialize_vm(entropy: &[u64; 16], registers: &mut RegisterFile) -> VmConfiguration {
    for i in 0..4 {
        registers.a[i] = FpuRegister::from_bits(
            small_positive_float_bits(entropy[i * 2]),
            small_positive_float_bits(entropy[i * 2 + 1]),
        );
    }

    let ma = (entropy[8] & CACHE_LINE_ALIGN_MASK) as u32;
    let mx = entropy[10] as u32;

    let address = entropy[12];

    let read_regs = [
        (address & 1) as usize,
        2 + ((address >> 1) & 1) as usize,
        4 + ((address >> 2) & 1) as usize,
        6 + ((address >> 3) & 1) as usize,
    ];

    let dataset_offset = (entropy[13] % (DATASET_EXTRA_ITEMS + 1)) * DATASET_ITEM_SIZE;

    let e_masks = [float_mask(entropy[14]), float_mask(entropy[15])];

    VmConfiguration {
        ma,
        mx,
        read_regs,
        dataset_offset,
        e_masks,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zero_entropy_initialization() {
        let entropy = [0u64; 16];
        let mut registers = RegisterFile::new();

        let config = initialize_vm(&entropy, &mut registers);

        assert_eq!(config.ma, 0);
        assert_eq!(config.mx, 0);
        assert_eq!(config.read_regs, [0, 2, 4, 6]);
        assert_eq!(config.dataset_offset, 0);

        assert_eq!(config.e_masks, [0x3000000000000000; 2]);

        for register in registers.a {
            assert_eq!(register.bits(), [0x3ff0000000000000; 2]);
        }
    }

    #[test]
    fn address_register_selection() {
        let mut entropy = [0u64; 16];
        entropy[12] = 0b1111;

        let mut registers = RegisterFile::new();
        let config = initialize_vm(&entropy, &mut registers);

        assert_eq!(config.read_regs, [1, 3, 5, 7]);
    }

    #[test]
    fn dataset_offset_is_aligned() {
        let mut entropy = [0u64; 16];
        entropy[13] = u64::MAX;

        let mut registers = RegisterFile::new();
        let config = initialize_vm(&entropy, &mut registers);

        assert_eq!(config.dataset_offset % 64, 0);
        assert!(config.dataset_offset <= DATASET_EXTRA_SIZE);
    }

    #[test]
    fn float_bits_preserve_mantissa() {
        let entropy = 0x000a_bcde_f123_4567u64;

        let result = small_positive_float_bits(entropy);

        assert_eq!(result & MANTISSA_MASK, entropy & MANTISSA_MASK);
    }

    #[test]
    fn mx_preserves_all_64_bits() {
        let mut entropy = [0u64; 16];
        entropy[10] = 0xfedc_ba98_7654_3210;

        let mut registers = RegisterFile::new();
        let config = initialize_vm(&entropy, &mut registers);

        assert_eq!(config.mx, entropy[10] as u32);
    }
}

#[cfg(test)]
mod entropy_reference_tests {
    use super::*;

    #[test]
    fn matches_cpp_entropy_reference() {
        let entropy = [
            0x9e3779b97f4a7c15,
            0x3c6ef372fe94f82a,
            0xdaa66d2c7ddf743f,
            0x78dde6e5fd29f054,
            0x1715609f7c746c69,
            0xb54cda58fbbee87e,
            0x538454127b096493,
            0xf1bbcdcbfa53e0a8,
            0x8ff34785799e5cbd,
            0x2e2ac13ef8e8d8d2,
            0xcc623af8783354e7,
            0x6a99b4b1f77dd0fc,
            0x08d12e6b76c84d11,
            0xa708a824f612c926,
            0x454021de755d453b,
            0xe3779b97f4a7c150,
        ];

        let expected_a = [
            0x412779b97f4a7c15,
            0x406ef372fe94f82a,
            0x41a66d2c7ddf743f,
            0x40ede6e5fd29f054,
            0x4015609f7c746c69,
            0x415cda58fbbee87e,
            0x409454127b096493,
            0x41dbcdcbfa53e0a8,
        ];

        let mut registers = RegisterFile::new();
        let config = initialize_vm(&entropy, &mut registers);

        for i in 0..4 {
            let actual = registers.a[i].bits();

            assert_eq!(actual[0], expected_a[i * 2], "A{} LO no coincide", i);

            assert_eq!(actual[1], expected_a[i * 2 + 1], "A{} HI no coincide", i);
        }

        assert_eq!(config.ma, 0x799e5c80);
        assert_eq!(config.mx, 0x783354e7);
        assert_eq!(config.read_regs, [1, 2, 4, 6]);
        assert_eq!(config.dataset_offset, 11_684_224);
        assert_eq!(config.e_masks, [0x34000000001d453b, 0x3e0000000027c150]);

        println!("DEEPHASH VM INIT: 16/16 valores coincidentes");
    }
}
